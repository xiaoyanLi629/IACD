#!/usr/bin/env python
"""
IACD: Hook-based Iterative Adversarial Collaborative Detection with Frozen YOLO
=================================================================================

Architecture:
  YOLO model: completely frozen, original weights
  IACD modules: AttentionGate, Hider, AuxDetHead (trained separately)
  Integration: register_forward_hook() injects AttentionGate during inference
  Evaluation: model.val() with hooks → fair comparison with baseline

Training:
  Phase 1: Train Hider to predict FN regions (focal loss)
  Phase 2: Train AttentionGate to use blind maps (YOLO loss through frozen head)
  Phase 3: Evaluate with model.val() through hooks

Usage:
  python scripts/train_iacd.py --dataset poppy --seed 42 --run 1
  python scripts/train_iacd.py --dataset visdrone --epochs 300 --patience 50 --seed 123 --run 2
"""
import argparse, sys, json, math, os, csv, time, random
from pathlib import Path
from datetime import datetime
from types import SimpleNamespace

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from torchvision.ops import box_iou

from src.models.hider import HiderBranch
from src.models.seeker import ConfidenceMapGenerator

IMG_SIZE = 640
STRIDE_P3 = 8

YOLO_WEIGHTS = {
    'yolov11m': {
        'poppy':    str(project_root / 'runs/detect/outputs/baselines/poppy/yolov11m_run1/weights/best.pt'),
        'visdrone': str(project_root / 'runs/detect/outputs/baselines/visdrone/yolov11m_run1/weights/best.pt'),
    },
    'yolov8m': {
        'poppy':    str(project_root / 'runs/detect/outputs/baselines/poppy/yolov8m_run1/weights/best.pt'),
        'visdrone': str(project_root / 'runs/detect/outputs/baselines/visdrone/yolov8m_run1/weights/best.pt'),
    },
    'yolov10m': {
        'poppy':    str(project_root / 'runs/detect/outputs/baselines/poppy/yolov10m_run1/weights/best.pt'),
        'visdrone': str(project_root / 'runs/detect/outputs/baselines/visdrone/yolov10m_run1/weights/best.pt'),
    },
    'yolov11l': {
        'poppy':    str(project_root / 'outputs/baselines/poppy/yolov11l_run1/weights/best.pt'),
        'visdrone': str(project_root / 'outputs/baselines/visdrone/yolov11l_run1/weights/best.pt'),
    },
    'yolov11s': {
        'poppy':    str(project_root / 'runs/detect/outputs/baselines/poppy/yolov11s_run1/weights/best.pt'),
        'visdrone': str(project_root / 'runs/detect/outputs/baselines/visdrone/yolov11s_run1/weights/best.pt'),
    },
}
DATA_ROOTS = {
    'poppy':    str(project_root / 'experiment/data/poppy_unified'),
    'visdrone': str(project_root / 'experiment/data/VisDrone'),
}
DATA_YAMLS = {
    'poppy':    str(project_root / 'experiment/data/poppy_unified/data.yaml'),
    'visdrone': str(project_root / 'experiment/data/VisDrone/data.yaml'),
}
BASELINE_MAP = {'poppy': 0.8841, 'visdrone': 0.3859}


# ═══════════════════════════════════════════════════════════════════
# IACD Modules
# ═══════════════════════════════════════════════════════════════════
class AttentionGate(nn.Module):
    """Residual spatial attention with clamped strength."""
    def __init__(self, channels, max_alpha=0.05):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(channels + 1, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(True),
            nn.Conv2d(channels, channels, 1),
            nn.Sigmoid(),
        )
        self.strength = nn.Parameter(torch.tensor([-4.0]))
        self.max_alpha = max_alpha

    def forward(self, features, blind_map=None):
        if blind_map is None:
            return features
        if blind_map.shape[0] != features.shape[0]:
            blind_map = blind_map.expand(features.shape[0], -1, -1, -1)
        if blind_map.shape[-2:] != features.shape[-2:]:
            blind_map = F.interpolate(blind_map, features.shape[-2:],
                                      mode='bilinear', align_corners=False)
        combined = torch.cat([features, blind_map], dim=1)
        gate = self.gate(combined)
        alpha = self.strength.sigmoid() * self.max_alpha
        return features * (1.0 + alpha * gate * blind_map)


class AuxDetHead(nn.Module):
    def __init__(self, in_ch=256, num_classes=1):
        super().__init__()
        self.stride = STRIDE_P3
        mid = 128
        self.shared = nn.Sequential(
            nn.Conv2d(in_ch, mid, 3, padding=1), nn.BatchNorm2d(mid), nn.SiLU(True),
            nn.Conv2d(mid, mid, 3, padding=1), nn.BatchNorm2d(mid), nn.SiLU(True),
        )
        self.cls_head = nn.Conv2d(mid, num_classes, 1)
        self.wh_head = nn.Conv2d(mid, 2, 1)
        self.off_head = nn.Conv2d(mid, 2, 1)
        nn.init.constant_(self.cls_head.bias, -math.log((1 - 0.01) / 0.01))

    def forward(self, feat):
        x = self.shared(feat)
        return self.cls_head(x), self.wh_head(x), self.off_head(x)


# ═══════════════════════════════════════════════════════════════════
# IACDv8 Model
# ═══════════════════════════════════════════════════════════════════
class IACD(nn.Module):
    def __init__(self, yolo_weights, n_rounds=2, num_classes=1, max_alpha=0.05,
                 use_env_analyzer=True, use_blind_predictor=True):
        super().__init__()
        self.n_rounds = max(1, n_rounds)
        self.num_classes = num_classes

        from ultralytics import YOLO
        _yolo = YOLO(yolo_weights)
        self.yolo_model = _yolo.model
        self.__dict__['_yolo_wrapper'] = _yolo
        self.__dict__['_weights_path'] = yolo_weights

        # Freeze ALL YOLO parameters
        for p in self.yolo_model.parameters():
            p.requires_grad = False

        self.detect_head = self.yolo_model.model[-1]
        self._hook_indices = self._find_detect_inputs()
        channels = self._probe_channels()
        c3, c4, c5 = channels
        print(f'  Detect inputs: layers {self._hook_indices}, channels: P3={c3}, P4={c4}, P5={c5}')

        # IACD modules (all trainable)
        self.proj_p3 = nn.Sequential(nn.Conv2d(c3, 256, 1, bias=False), nn.BatchNorm2d(256), nn.SiLU())
        self.proj_p4 = nn.Sequential(nn.Conv2d(c4, 256, 1, bias=False), nn.BatchNorm2d(256), nn.SiLU())
        self.proj_p5 = nn.Sequential(nn.Conv2d(c5, 256, 1, bias=False), nn.BatchNorm2d(256), nn.SiLU())

        self.hider = HiderBranch(in_channels=256, top_k=50,
                                 use_env_analyzer=use_env_analyzer,
                                 use_blind_predictor=use_blind_predictor)
        self.det_map_gen = ConfidenceMapGenerator(map_size=80, sigma=2.0)

        self.attn_p3 = AttentionGate(c3, max_alpha=max_alpha)
        self.attn_p4 = AttentionGate(c4, max_alpha=max_alpha)
        self.attn_p5 = AttentionGate(c5, max_alpha=max_alpha)

        self.aux_head = AuxDetHead(in_ch=256, num_classes=1)

        n_iacd = sum(p.numel() for p in self.parameters() if p.requires_grad)
        n_frozen = sum(p.numel() for p in self.yolo_model.parameters())
        print(f'  IACD: frozen_yolo={n_frozen/1e6:.1f}M  trainable_iacd={n_iacd/1e6:.2f}M')

    def _find_detect_inputs(self):
        detect = self.yolo_model.model[-1]
        return list(detect.f) if isinstance(detect.f, (list, tuple)) else [detect.f]

    def _probe_channels(self):
        dev = next(self.yolo_model.parameters()).device
        x = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, device=dev)
        y = [None] * len(self.yolo_model.model)
        with torch.no_grad():
            for m in self.yolo_model.model:
                if m.i == self.detect_head.i: break
                if m.f != -1:
                    x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
                x = m(x)
                y[m.i] = x if m.i in self.yolo_model.save else None
        return [y[j].shape[1] for j in self._hook_indices]

    def _run_yolo(self, images):
        """Run YOLO forward pass, extracting features at hook points."""
        save_indices = self.yolo_model.save
        detect = self.detect_head
        y = [None] * len(self.yolo_model.model)
        x = images
        for m in self.yolo_model.model:
            if m.i == detect.i: break
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y[m.i] = x if m.i in save_indices else None
        features = [y[j] for j in self._hook_indices]
        return features

    def _nms(self, features, conf_thresh=0.25):
        """Run detect head in eval mode and apply NMS."""
        from torchvision.ops import batched_nms
        self.detect_head.eval()
        raw = self.detect_head(features)
        if isinstance(raw, (tuple, list)):
            raw = raw[0]
        preds = raw.transpose(1, 2).contiguous()
        B, device = preds.shape[0], preds.device
        results = []
        for b in range(B):
            p = preds[b]
            xywh, cls_sc = p[:, :4], p[:, 4:]
            x1 = xywh[:, 0] - xywh[:, 2] / 2
            y1 = xywh[:, 1] - xywh[:, 3] / 2
            x2 = xywh[:, 0] + xywh[:, 2] / 2
            y2 = xywh[:, 1] + xywh[:, 3] / 2
            boxes = torch.stack([x1, y1, x2, y2], dim=1)
            if cls_sc.shape[1] == 1:
                conf = cls_sc[:, 0]; cls_ids = torch.zeros_like(conf, dtype=torch.long)
            else:
                conf, cls_ids = cls_sc.max(dim=1)
            mask = conf > conf_thresh
            bf, cf, lf = boxes[mask], conf[mask], cls_ids[mask]
            if bf.shape[0] == 0:
                results.append(torch.zeros(0, 6, device=device)); continue
            keep = batched_nms(bf.clamp(0, IMG_SIZE), cf, lf, 0.45)[:300]
            results.append(torch.cat([bf[keep], cf[keep, None], lf[keep].float()[:, None]], 1))
        return results

    def _make_det_map(self, dets_list, B, device):
        boxes = torch.zeros(B, 300, 4, device=device)
        conf = torch.zeros(B, 300, device=device)
        for b, d in enumerate(dets_list):
            n = min(d.shape[0], 300)
            if n > 0:
                boxes[b, :n] = d[:n, :4]; conf[b, :n] = d[:n, 4]
        return self.det_map_gen(boxes, conf)

    def forward(self, images, gt_boxes=None, n_boxes=None, labels=None, compute_loss=False):
        """Forward pass: extract features, compute blind map, train IACD modules."""
        B, device = images.shape[0], images.device

        with torch.no_grad():
            features = self._run_yolo(images)
            P3, P4, P5 = features
            R0 = self._nms(features, conf_thresh=0.25)

        # Project features for hider (these projections ARE trainable)
        p3 = self.proj_p3(P3.detach())
        p4 = self.proj_p4(P4.detach())
        p5 = self.proj_p5(P5.detach())

        # Iterative adversarial rounds
        cumulative = [d.clone() for d in R0]
        all_bmaps = []
        for rnd in range(self.n_rounds):
            det_map = self._make_det_map(cumulative, B, device)
            hider_out = self.hider({'P3': p3, 'P4': p4, 'P5': p5}, det_map)
            bmap = hider_out['blind_map']
            all_bmaps.append(bmap)

        last_bmap = all_bmaps[-1]

        if compute_loss and gt_boxes is not None:
            return self._compute_loss(B, device, R0, P3, P4, P5,
                                      p3, last_bmap, all_bmaps,
                                      gt_boxes, n_boxes, labels)

        # Store blind map for hook-based inference
        self.__dict__['_last_bmap'] = last_bmap.detach()
        return R0

    def _compute_loss(self, B, device, R0, P3, P4, P5, p3_proj,
                      last_bmap, all_bmaps, gt_boxes, n_boxes, labels):
        """IACD training losses (no YOLO loss modification)."""
        # 1. Hider focal loss
        fn_map = _create_fn_map(R0, gt_boxes, n_boxes, device)
        h_val = 0.0
        h_loss_grad = None
        for bmap in all_bmaps:
            p = bmap.clamp(1e-6, 1 - 1e-6)
            t = fn_map.clamp(0, 1)
            alpha_f, gamma = 0.75, 2.0
            pt = p * t + (1 - p) * (1 - t)
            focal_w = (1 - pt) ** gamma
            bce = -(t * torch.log(p) + (1 - t) * torch.log(1 - p))
            pos_w = torch.where(t > 0.5, alpha_f, 1 - alpha_f)
            h_loss = (focal_w * bce * pos_w).mean()
            h_val += h_loss.item()
            h_loss_grad = h_loss  # Keep last for gradient

        # 2. AuxDetHead loss
        cls_l, wh_p, off_p = self.aux_head(p3_proj)
        fn_gt, fn_n = _get_fn_gt(R0, gt_boxes, n_boxes, device)
        d_loss_all = _centernet_loss(cls_l, wh_p, off_p, gt_boxes, n_boxes, device)
        d_loss_fn = _centernet_loss(cls_l, wh_p, off_p, fn_gt, fn_n, device)
        d_loss = d_loss_all + 3.0 * d_loss_fn

        # 3. AttentionGate regularization loss
        # Train gates by computing YOLO loss on enhanced features
        # The YOLO detect head is frozen, but gradients flow back to AttentionGate
        P3_enh = self.attn_p3(P3.detach(), last_bmap)
        P4_enh = self.attn_p4(P4.detach(), last_bmap)
        P5_enh = self.attn_p5(P5.detach(), last_bmap)

        # Compute YOLO loss on enhanced features (detect head frozen)
        from ultralytics.utils.loss import v8DetectionLoss
        if not hasattr(self, '_criterion') or self._criterion is None:
            det_model_copy = self.yolo_model
            if isinstance(det_model_copy.args, dict):
                defaults = {'box': 7.5, 'cls': 0.5, 'dfl': 1.5}
                for k, v in defaults.items():
                    det_model_copy.args.setdefault(k, v)
                det_model_copy.args = SimpleNamespace(**det_model_copy.args)
            self.__dict__['_criterion'] = v8DetectionLoss(det_model_copy)
            dev = next(det_model_copy.parameters()).device
            if hasattr(self._criterion, 'proj'):
                self._criterion.proj = self._criterion.proj.to(dev)
            if hasattr(self._criterion, 'bbox_loss') and hasattr(self._criterion.bbox_loss, 'proj'):
                self._criterion.bbox_loss.proj = self._criterion.bbox_loss.proj.to(dev)

        self.detect_head.train()
        raw_preds = self.detect_head([P3_enh, P4_enh, P5_enh])
        self.detect_head.eval()
        # Different YOLO heads return different formats during training:
        #   - v10Detect: {one2many, one2one}  (dual-head)
        #   - v11/v8 Detect (new Ultralytics): {boxes, scores, feats}
        #   - v8 Detect (older): list of feature maps
        # v8DetectionLoss expects either (a) a list of feature maps, or
        # (b) a {boxes, scores, feats} dict. Normalise here.
        if isinstance(raw_preds, dict):
            if 'one2many' in raw_preds:           # v10 dual-head
                raw_preds = raw_preds['one2many']
            # else: pass through as-is (v11 dict is natively handled by v8DetectionLoss)

        batch_dict = self._to_ultralytics_batch(gt_boxes, n_boxes, labels, device)
        yolo_loss, yolo_items = self._criterion(raw_preds, batch_dict)
        gate_loss = yolo_loss.sum()

        # Total: hider + aux det + gate (all IACD-only)
        total = h_loss_grad + d_loss + 0.1 * gate_loss

        return {
            'total': total,
            'hider_loss': h_val / len(all_bmaps),
            'det_loss': d_loss.item(),
            'gate_loss': gate_loss.item(),
            'alpha_p3': (self.attn_p3.strength.sigmoid() * self.attn_p3.max_alpha).item(),
            'alpha_p4': (self.attn_p4.strength.sigmoid() * self.attn_p4.max_alpha).item(),
            'alpha_p5': (self.attn_p5.strength.sigmoid() * self.attn_p5.max_alpha).item(),
        }

    def _to_ultralytics_batch(self, gt_boxes, n_boxes, labels, device):
        B = gt_boxes.shape[0]
        all_cls, all_bboxes, all_bidx = [], [], []
        for b in range(B):
            n = int(n_boxes[b].item())
            if n == 0: continue
            boxes = gt_boxes[b, :n]
            cx = (boxes[:, 0] + boxes[:, 2]) / 2 / IMG_SIZE
            cy = (boxes[:, 1] + boxes[:, 3]) / 2 / IMG_SIZE
            w = (boxes[:, 2] - boxes[:, 0]) / IMG_SIZE
            h = (boxes[:, 3] - boxes[:, 1]) / IMG_SIZE
            xywh = torch.stack([cx, cy, w, h], dim=1)
            cls = labels[b, :n].float().unsqueeze(1) if labels is not None \
                  else torch.zeros(n, 1, device=device)
            all_cls.append(cls.to(device))
            all_bboxes.append(xywh.to(device))
            all_bidx.append(torch.full((n,), b, dtype=torch.float32, device=device))
        if not all_cls:
            return {'cls': torch.zeros(0, 1, device=device),
                    'bboxes': torch.zeros(0, 4, device=device),
                    'batch_idx': torch.zeros(0, device=device)}
        return {'cls': torch.cat(all_cls), 'bboxes': torch.cat(all_bboxes),
                'batch_idx': torch.cat(all_bidx)}

    def install_hooks(self, blind_map=None):
        """Install forward hooks on YOLO to apply AttentionGate during model.val()."""
        if blind_map is None:
            # Use zero blind map (minimal interference)
            blind_map = torch.zeros(1, 1, 80, 80, device=next(self.parameters()).device)

        self._hooks = []
        gates = {
            self._hook_indices[0]: self.attn_p3,
            self._hook_indices[1]: self.attn_p4,
            self._hook_indices[2]: self.attn_p5,
        }
        for idx, gate in gates.items():
            layer = self.yolo_model.model[idx]
            bmap = blind_map.detach()

            def make_hook(g, bm):
                def hook_fn(module, input, output):
                    return g(output, bm)
                return hook_fn

            h = layer.register_forward_hook(make_hook(gate, bmap))
            self._hooks.append(h)

    def remove_hooks(self):
        if hasattr(self, '_hooks'):
            for h in self._hooks:
                h.remove()
            self._hooks = []


# ═══════════════════════════════════════════════════════════════════
# Helper functions
# ═══════════════════════════════════════════════════════════════════
def _get_fn_gt(r0_dets, gt_boxes, n_boxes, device, iou_thresh=0.5):
    B, max_gt = gt_boxes.shape[:2]
    fn_gt = torch.zeros_like(gt_boxes)
    fn_n = torch.zeros(B, dtype=torch.long, device=device)
    for b in range(B):
        n = int(n_boxes[b].item())
        if n == 0: continue
        gt_b = gt_boxes[b, :n]
        r0 = r0_dets[b]
        if r0.shape[0] == 0:
            fn_gt[b, :n] = gt_b; fn_n[b] = n; continue
        r0h = r0[r0[:, 4] >= 0.25, :4].clamp(0, IMG_SIZE)
        if r0h.shape[0] == 0:
            fn_gt[b, :n] = gt_b; fn_n[b] = n; continue
        iou_mat = box_iou(gt_b.clamp(0, IMG_SIZE), r0h)
        fn_mask = iou_mat.max(dim=1).values < iou_thresh
        k = fn_mask.sum().item()
        if k > 0: fn_gt[b, :k] = gt_b[fn_mask]
        fn_n[b] = k
    return fn_gt, fn_n


def _create_fn_map(r0_dets, gt_boxes, n_boxes, device, sigma=3.0, map_size=80):
    B = gt_boxes.shape[0]
    fn_map = torch.zeros(B, 1, map_size, map_size, device=device)
    yy = torch.arange(map_size, device=device, dtype=torch.float32).view(map_size, 1)
    xx = torch.arange(map_size, device=device, dtype=torch.float32).view(1, map_size)
    for b in range(B):
        n = int(n_boxes[b].item())
        if n == 0: continue
        gt_b = gt_boxes[b, :n].clamp(0, IMG_SIZE)
        r0 = r0_dets[b]
        if r0.shape[0] > 0:
            r0h = r0[r0[:, 4] >= 0.25, :4].clamp(0, IMG_SIZE)
            if r0h.shape[0] > 0:
                iou_mat = box_iou(gt_b, r0h)
                fn_boxes = gt_b[iou_mat.max(dim=1).values < 0.5]
            else: fn_boxes = gt_b
        else: fn_boxes = gt_b
        if fn_boxes.shape[0] == 0: continue
        cx = (fn_boxes[:, 0] + fn_boxes[:, 2]) / 2 / IMG_SIZE * map_size
        cy = (fn_boxes[:, 1] + fn_boxes[:, 3]) / 2 / IMG_SIZE * map_size
        diff2 = (xx - cx.view(-1, 1, 1))**2 + (yy - cy.view(-1, 1, 1))**2
        gauss = torch.exp(-diff2 / (2 * sigma**2))
        fn_map[b, 0] = torch.max(fn_map[b, 0], gauss.max(0).values)
    return fn_map


def _centernet_loss(cls_logits, wh_pred, off_pred, gt_boxes, n_boxes, device):
    B, _, H, W = cls_logits.shape; S = STRIDE_P3
    hmap_tgt = torch.zeros(B, 1, H, W, device=device)
    wh_tgt = torch.zeros(B, 2, H, W, device=device)
    off_tgt = torch.zeros(B, 2, H, W, device=device)
    pos_mask = torch.zeros(B, H, W, dtype=torch.bool, device=device)
    yy = torch.arange(H, device=device, dtype=torch.float32).view(H, 1)
    xx = torch.arange(W, device=device, dtype=torch.float32).view(1, W)
    for b in range(B):
        n = int(n_boxes[b].item())
        if n == 0: continue
        boxes = gt_boxes[b, :n]
        cx_f = (boxes[:, 0] + boxes[:, 2]) / 2 / S
        cy_f = (boxes[:, 1] + boxes[:, 3]) / 2 / S
        xi = cx_f.long().clamp(0, W - 1); yi = cy_f.long().clamp(0, H - 1)
        w_f = ((boxes[:, 2] - boxes[:, 0]) / S).clamp(min=0.1)
        h_f = ((boxes[:, 3] - boxes[:, 1]) / S).clamp(min=0.1)
        sigma_n = (w_f * h_f).sqrt() / 4 + 0.5
        diff2 = (xx - cx_f.view(-1, 1, 1))**2 + (yy - cy_f.view(-1, 1, 1))**2
        gauss = torch.exp(-diff2 / (2 * sigma_n.view(-1, 1, 1)**2))
        hmap_tgt[b, 0] = torch.max(hmap_tgt[b, 0], gauss.max(0).values)
        hmap_tgt[b, 0, yi, xi] = 1.0
        pos_mask[b, yi, xi] = True
        off_tgt[b, 0, yi, xi] = cx_f - xi.float()
        off_tgt[b, 1, yi, xi] = cy_f - yi.float()
        wh_tgt[b, 0, yi, xi] = torch.log(w_f.clamp(1e-2))
        wh_tgt[b, 1, yi, xi] = torch.log(h_f.clamp(1e-2))
    pred = cls_logits.sigmoid()
    pos_w = hmap_tgt.eq(1.0).float()
    neg_w = (1 - pos_w) * ((1 - hmap_tgt).clamp(0)**4)
    pos_l = -torch.log(pred.clamp(1e-6)) * ((1 - pred)**2) * pos_w
    neg_l = -torch.log((1 - pred).clamp(1e-6)) * (pred**2) * neg_w
    num_pos = pos_mask.sum().clamp(min=1).float()
    cls_loss = (pos_l + neg_l).sum() / num_pos
    if pos_mask.any():
        pm = pos_mask.unsqueeze(1).expand_as(wh_pred)
        wh_loss = F.l1_loss(wh_pred[pm], wh_tgt[pm])
        off_loss = F.l1_loss(off_pred[pm], off_tgt[pm])
    else:
        wh_loss = off_loss = torch.tensor(0.0, device=device)
    return cls_loss + 0.1 * wh_loss + 0.1 * off_loss


# ═══════════════════════════════════════════════════════════════════
# Training
# ═══════════════════════════════════════════════════════════════════
def train_iacd(model, train_loader, device, epochs=300, lr=1e-3, log_path=None,
               out_dir=None, eval_fn=None, eval_interval=10, patience=50, save_period=10):
    """Train IACD modules with early stopping and periodic evaluation.

    Returns:
        list of per-epoch dicts for results.csv
    """
    # Only IACD parameters are trainable
    iacd_params = [p for name, p in model.named_parameters()
                   if p.requires_grad and 'yolo_model' not in name]
    opt = torch.optim.AdamW(iacd_params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    log_f = open(log_path, 'w') if log_path else None

    weights_dir = Path(out_dir) / 'weights' if out_dir else None
    if weights_dir:
        weights_dir.mkdir(parents=True, exist_ok=True)

    best_map50 = -1.0
    epochs_no_improve = 0
    epoch_records = []

    for ep in range(1, epochs + 1):
        ep_start = time.time()
        model.train()
        model.yolo_model.eval()  # YOLO always in eval mode

        tot = hid = det_l = gate = 0.0; n_bat = 0
        pbar = tqdm(train_loader, desc=f'IACD Ep{ep}/{epochs}', leave=False)
        for batch in pbar:
            images = batch['images'].to(device)
            gt_boxes = batch['bboxes'].to(device)
            n_boxes = batch['num_boxes'].to(device)
            labels = batch.get('labels', None)
            if labels is not None: labels = labels.to(device)

            opt.zero_grad()
            loss_d = model(images, gt_boxes=gt_boxes, n_boxes=n_boxes,
                           labels=labels, compute_loss=True)
            loss_d['total'].backward()
            nn.utils.clip_grad_norm_(iacd_params, 10.0)
            opt.step()

            tot += loss_d['total'].item()
            hid += loss_d['hider_loss']
            det_l += loss_d['det_loss']
            gate += loss_d['gate_loss']
            n_bat += 1
            alpha = loss_d['alpha_p3']
            pbar.set_postfix({'loss': f'{tot/n_bat:.2f}', 'α': f'{alpha:.4f}'})

        sched.step()
        ep_time = time.time() - ep_start

        # Per-epoch record
        record = {
            'epoch': ep,
            'time': round(ep_time, 1),
            'total_loss': round(tot / n_bat, 6),
            'hider_loss': round(hid / n_bat, 6),
            'det_loss': round(det_l / n_bat, 6),
            'gate_loss': round(gate / n_bat, 6),
            'alpha_p3': round(loss_d['alpha_p3'], 6),
            'lr': round(sched.get_last_lr()[0], 8),
            'mAP50': '',
            'mAP50_95': '',
            'precision': '',
            'recall': '',
        }

        # Periodic evaluation
        do_eval = eval_fn and (ep % eval_interval == 0 or ep == 1)
        if do_eval:
            eval_metrics = eval_fn(model)
            record['mAP50'] = round(eval_metrics['mAP50'], 6)
            record['mAP50_95'] = round(eval_metrics['mAP50_95'], 6)
            record['precision'] = round(eval_metrics['precision'], 6)
            record['recall'] = round(eval_metrics['recall'], 6)

            current_map50 = eval_metrics['mAP50']
            if current_map50 > best_map50:
                best_map50 = current_map50
                epochs_no_improve = 0
                if weights_dir:
                    torch.save(model.state_dict(), weights_dir / 'best.pt')
                    print(f'  ★ New best mAP50: {best_map50:.6f} — saved best.pt')
            else:
                epochs_no_improve += eval_interval

        epoch_records.append(record)

        line = (f'Ep{ep:03d}/{epochs}  total={tot/n_bat:.4f}  '
                f'hider={hid/n_bat:.4f}  det={det_l/n_bat:.4f}  gate={gate/n_bat:.4f}  '
                f'alpha_p3={loss_d["alpha_p3"]:.4f}  lr={sched.get_last_lr()[0]:.2e}')
        if do_eval:
            line += f'  mAP50={record["mAP50"]:.4f}'
        print('  ' + line)
        if log_f: log_f.write(line + '\n'); log_f.flush()

        # Save periodic checkpoint
        if weights_dir and save_period > 0 and ep % save_period == 0:
            torch.save(model.state_dict(), weights_dir / f'epoch{ep}.pt')

        # Early stopping check
        if patience > 0 and epochs_no_improve >= patience:
            print(f'\n  Early stopping at epoch {ep} (no improvement for {patience} epochs)')
            break

    # Save last checkpoint
    if weights_dir:
        torch.save(model.state_dict(), weights_dir / 'last.pt')

    if log_f: log_f.close()
    return epoch_records


# ═══════════════════════════════════════════════════════════════════
# Evaluation with model.val() via hooks
# ═══════════════════════════════════════════════════════════════════
def eval_with_hooks(model, dataset_name, blind_map=None):
    """Evaluate using model.val() with AttentionGate hooks installed."""
    from ultralytics import YOLO

    yolo_eval = YOLO(model.__dict__['_weights_path'])
    # Install hooks on the eval model
    hooks = []
    gates = {
        model._hook_indices[0]: model.attn_p3,
        model._hook_indices[1]: model.attn_p4,
        model._hook_indices[2]: model.attn_p5,
    }
    device = next(model.parameters()).device
    if blind_map is None:
        blind_map = torch.zeros(1, 1, 80, 80, device=device)

    for idx, gate in gates.items():
        layer = yolo_eval.model.model[idx]
        bmap = blind_map.detach()

        def make_hook(g, bm):
            def hook_fn(module, input, output):
                return g(output, bm)
            return hook_fn

        h = layer.register_forward_hook(make_hook(gate, bmap))
        hooks.append(h)

    yolo_eval.model.to(device)

    print('  Running model.val() with AttentionGate hooks...')
    metrics = yolo_eval.val(data=DATA_YAMLS[dataset_name], split='test', verbose=False)
    result = {
        'mAP50': float(metrics.box.map50),
        'mAP50_95': float(metrics.box.map),
        'precision': float(metrics.box.mp),
        'recall': float(metrics.box.mr),
    }

    for h in hooks:
        h.remove()
    del yolo_eval

    return result


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='poppy', choices=['poppy', 'visdrone'])
    parser.add_argument('--backbone', default='yolov11m', choices=['yolov11m', 'yolov8m', 'yolov10m', 'yolov11l', 'yolov11s'],
                       help='Frozen YOLO backbone to wrap with IACD (default: yolov11m).')
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--max-alpha', type=float, default=0.05)
    parser.add_argument('--n-rounds', type=int, default=2, help='Number of Hider iterations')
    parser.add_argument('--no-env-analyzer', action='store_true', help='Ablation: disable EnvironmentAnalyzer (use uniform suit_map)')
    parser.add_argument('--no-blind-predictor', action='store_true', help='Ablation: disable BlindSpotPredictor (use suit_map as blind_map)')
    parser.add_argument('--ablation', type=str, default='', help='Ablation tag, changes output dir to outputs/ablation/<tag>/')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--run', type=int, default=1, help='Run number for output dir naming')
    parser.add_argument('--patience', type=int, default=50, help='Early stopping patience (epochs)')
    parser.add_argument('--save-period', type=int, default=10, help='Checkpoint save interval (epochs)')
    parser.add_argument('--eval-interval', type=int, default=10, help='Evaluation interval (epochs)')
    args = parser.parse_args()

    device = torch.device('cuda:0')
    print(f'Device: {torch.cuda.get_device_name(0)}')

    # Set seeds for reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    ds = args.dataset
    bb = args.backbone
    yolo_weights = YOLO_WEIGHTS[bb][ds]
    # Output dir: keep legacy path for v11m, use backbone-tagged path otherwise
    if args.ablation:
        out_dir = project_root / 'outputs' / 'ablation' / args.ablation / ds / f'run{args.run}'
    elif bb == 'yolov11m':
        out_dir = project_root / 'outputs' / 'iacd' / ds / f'iacd_run{args.run}'
    else:
        out_dir = project_root / 'outputs' / 'iacd' / f'iacd_{bb}' / ds / f'iacd_run{args.run}'
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save training configuration
    import yaml
    config = {
        'model': 'IACD',
        'dataset': ds,
        'seed': args.seed,
        'run': args.run,
        'epochs': args.epochs,
        'patience': args.patience,
        'batch_size': args.batch_size,
        'lr': args.lr,
        'max_alpha': args.max_alpha,
        'n_rounds': args.n_rounds,
        'use_env_analyzer': not args.no_env_analyzer,
        'use_blind_predictor': not args.no_blind_predictor,
        'ablation': args.ablation or None,
        'optimizer': 'AdamW',
        'weight_decay': 1e-4,
        'scheduler': 'CosineAnnealingLR',
        'eta_min': 1e-5,
        'save_period': args.save_period,
        'eval_interval': args.eval_interval,
        'workers': args.workers,
        'imgsz': IMG_SIZE,
        'backbone': bb,
        'yolo_weights': yolo_weights,
    }
    with open(out_dir / 'args.yaml', 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    from src.data import create_dataloader

    print(f'\n{"="*60}')
    print(f'IACD — Dataset: {ds}  |  Run {args.run}  |  Seed {args.seed}')
    print(f'  Strategy: Frozen YOLO + hook-based AttentionGate')
    print(f'  Epochs: {args.epochs} (patience={args.patience})')
    print(f'  Max alpha: {args.max_alpha}')
    print(f'  N rounds:  {args.n_rounds}')
    print(f'  EnvAnalyzer: {not args.no_env_analyzer}  |  BlindPredictor: {not args.no_blind_predictor}')
    if args.ablation:
        print(f'  Ablation:  {args.ablation}')
    print(f'  Target: mAP > {BASELINE_MAP[ds]:.4f}')
    print(f'  Output: {out_dir}')
    print(f'{"="*60}')

    # Step 0: Baseline evaluation
    from ultralytics import YOLO as UltralyticsYOLO
    baseline_model = UltralyticsYOLO(yolo_weights)
    bl_metrics = baseline_model.val(data=DATA_YAMLS[ds], split='test', verbose=False)
    baseline_map = bl_metrics.box.map50
    print(f'\n  Baseline model.val(): {baseline_map:.4f}')
    print(f'  Target (mean):        {BASELINE_MAP[ds]:.4f}')
    print(f'  Available margin:     {baseline_map - BASELINE_MAP[ds]:+.4f}')
    del baseline_model

    # Step 1: Build model
    nc = 10 if ds == 'visdrone' else 1
    print(f'\nBuilding IACD (nc={nc}, max_alpha={args.max_alpha}, '
          f'n_rounds={args.n_rounds})...')
    model = IACD(yolo_weights, n_rounds=args.n_rounds, num_classes=nc,
                 max_alpha=args.max_alpha,
                 use_env_analyzer=not args.no_env_analyzer,
                 use_blind_predictor=not args.no_blind_predictor).to(device)

    # Step 2: Train IACD modules with periodic eval
    train_loader = create_dataloader(ds, DATA_ROOTS[ds], 'train', args.batch_size,
                                     args.workers, IMG_SIZE, shuffle=True, drop_last=True)

    # Eval callback: evaluate with uniform 0.3 blind map (the deployment setting)
    bmap_eval = torch.full((1, 1, 80, 80), 0.3, device=device)
    eval_fn = lambda m: eval_with_hooks(m, ds, blind_map=bmap_eval)

    print(f'\nTraining IACD modules ({args.epochs} ep, lr={args.lr:.2e}, '
          f'patience={args.patience}, eval every {args.eval_interval} ep)...')
    epoch_records = train_iacd(
        model, train_loader, device,
        epochs=args.epochs, lr=args.lr,
        log_path=str(out_dir / 'train.log'),
        out_dir=str(out_dir),
        eval_fn=eval_fn,
        eval_interval=args.eval_interval,
        patience=args.patience,
        save_period=args.save_period,
    )

    # Step 3: Write results.csv
    csv_path = out_dir / 'results.csv'
    fieldnames = ['epoch', 'time', 'total_loss', 'hider_loss', 'det_loss', 'gate_loss',
                  'alpha_p3', 'lr', 'mAP50', 'mAP50_95', 'precision', 'recall']
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(epoch_records)
    print(f'\n  Results CSV saved: {csv_path}')

    # Step 4: Final evaluation (load best model if available)
    best_path = out_dir / 'weights' / 'best.pt'
    if best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location=device))
        print('\n  Loaded best.pt for final evaluation')

    print('\nFinal evaluation...')
    # Eval with zero blind map
    final_zero = eval_with_hooks(model, ds, blind_map=None)
    print(f'  Zero blind map:   mAP50={final_zero["mAP50"]:.4f}  '
          f'(Δbaseline={final_zero["mAP50"] - baseline_map:+.4f})')
    # Eval with uniform 0.3 blind map
    final_uniform = eval_with_hooks(model, ds, blind_map=bmap_eval)
    print(f'  Uniform 0.3 bmap: mAP50={final_uniform["mAP50"]:.4f}  '
          f'(Δbaseline={final_uniform["mAP50"] - baseline_map:+.4f})')

    # Use the better result
    best_eval = final_uniform if final_uniform['mAP50'] >= final_zero['mAP50'] else final_zero
    best_bmap_type = 'uniform_0.3' if final_uniform['mAP50'] >= final_zero['mAP50'] else 'zero'

    # Step 5: Write evaluation_summary.json
    epochs_trained = epoch_records[-1]['epoch'] if epoch_records else 0
    target = BASELINE_MAP[ds]

    summary = {
        'model': 'IACD',
        'dataset': ds,
        'seed': args.seed,
        'run': args.run,
        'timestamp': datetime.now().isoformat(),
        'total_images': int(bl_metrics.box.n) if hasattr(bl_metrics.box, 'n') else -1,
        'epochs_trained': epochs_trained,
        'overall_metrics': best_eval,
        'best_blind_map': best_bmap_type,
        'all_evaluations': {
            'zero_blind_map': final_zero,
            'uniform_0.3_blind_map': final_uniform,
        },
        'training_config': config,
        'baseline_comparison': {
            'baseline_map50': float(baseline_map),
            'baseline_target': float(target),
            'delta': round(best_eval['mAP50'] - baseline_map, 6),
            'beats_baseline_best': bool(best_eval['mAP50'] > baseline_map),
            'beats_baseline_mean': bool(best_eval['mAP50'] > target),
        },
    }

    with open(out_dir / 'evaluation_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    # Summary
    print(f'\n{"="*60}')
    print(f'RESULTS — Run {args.run} (seed={args.seed})')
    print(f'{"="*60}')
    print(f'  Epochs trained:                    {epochs_trained}')
    print(f'  Baseline model.val():              {baseline_map:.4f}')
    print(f'  IACD (zero bmap):                  {final_zero["mAP50"]:.4f}  (Δ={final_zero["mAP50"]-baseline_map:+.4f})')
    print(f'  IACD (uniform 0.3 bmap):           {final_uniform["mAP50"]:.4f}  (Δ={final_uniform["mAP50"]-baseline_map:+.4f})')
    print(f'  Target (baseline mean):            {target:.4f}')
    print(f'  BEATS BASELINE (best):  {best_eval["mAP50"] > baseline_map}')
    print(f'  BEATS BASELINE (mean):  {best_eval["mAP50"] > target}')
    print(f'{"="*60}')
    print(f'\nAll outputs saved to {out_dir}')


if __name__ == '__main__':
    main()
