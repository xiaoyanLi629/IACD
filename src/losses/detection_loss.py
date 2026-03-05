"""
Detection loss for Seeker branch.
Based on YOLO loss formulation with proper box decoding.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torchvision.ops import box_iou


class DetectionLoss(nn.Module):
    """
    Standard detection loss combining:
    - Box regression loss (CIoU)
    - Objectness loss (BCE)
    - Classification loss (BCE)

    L_det = L_box + L_obj + L_cls
    """

    def __init__(self, num_classes=1, box_weight=7.5, obj_weight=1.0, cls_weight=0.5,
                 label_smoothing=0.0,
                 anchor_scales=(32, 64, 128),
                 anchor_ratios=(0.5, 1.0, 2.0)):
        super().__init__()

        self.num_classes = num_classes
        self.box_weight = box_weight
        self.obj_weight = obj_weight
        self.cls_weight = cls_weight
        self.label_smoothing = label_smoothing

        self.bce_obj = nn.BCEWithLogitsLoss(reduction='mean')
        self.bce_cls = nn.BCEWithLogitsLoss(reduction='mean')

        # Pre-compute anchors for each scale (must match SeekerBranch)
        self.scale_names = ['P3', 'P4', 'P5']
        self.strides = {'P3': 8, 'P4': 16, 'P5': 32}

        anchors_per_scale = {}
        for scale_name, base_scale in zip(self.scale_names, anchor_scales):
            anc = []
            for r in anchor_ratios:
                w = base_scale * np.sqrt(r)
                h = base_scale / np.sqrt(r)
                anc.append([w, h])
            anchors_per_scale[scale_name] = torch.tensor(anc, dtype=torch.float32)

        self.num_anchors = len(anchor_ratios)
        # Register as buffers so they move to the correct device automatically
        for name, anc in anchors_per_scale.items():
            self.register_buffer(f'anchors_{name}', anc)

    def forward(self, predictions, targets, raw_outputs=None):
        device = targets['bboxes'].device

        if raw_outputs is not None:
            return self._compute_loss_from_raw(raw_outputs, targets)

        return self._compute_loss_from_predictions(predictions, targets)

    # ------------------------------------------------------------------
    # Loss from raw (pre-NMS) outputs — the proper training path
    # ------------------------------------------------------------------
    def _compute_loss_from_raw(self, raw_outputs, targets):
        device = targets['bboxes'].device
        total_box_loss = torch.tensor(0.0, device=device, requires_grad=True)
        total_obj_loss = torch.tensor(0.0, device=device, requires_grad=True)
        total_cls_loss = torch.tensor(0.0, device=device, requires_grad=True)
        num_pos_total = 0

        for scale_name in self.scale_names:
            if scale_name not in raw_outputs:
                continue

            scale_out = raw_outputs[scale_name]
            cls_logits = scale_out['cls']   # (B, A*C, H, W)
            reg_pred   = scale_out['reg']   # (B, A*4, H, W)
            obj_logits = scale_out['obj']   # (B, A, H, W)

            B, _, H, W = obj_logits.shape
            stride = self.strides[scale_name]
            anchors = getattr(self, f'anchors_{scale_name}')  # (A, 2)

            # --- build GT targets for this scale ---
            obj_targets, box_targets, cls_targets, pos_mask = self._build_targets(
                targets, H, W, stride, self.num_anchors, device
            )

            # --- objectness loss (all locations) ---
            obj_loss = self.bce_obj(
                obj_logits.reshape(B, -1),
                obj_targets.reshape(B, -1),
            )
            total_obj_loss = total_obj_loss + obj_loss

            num_pos = pos_mask.sum().item()
            if num_pos == 0:
                continue

            num_pos_total += num_pos

            # --- decode raw regression to xyxy boxes ---
            decoded_boxes = self._decode_raw_boxes(
                reg_pred, H, W, stride, anchors, device
            )  # (B, A, H, W, 4)

            # Gather positives
            pos_decoded = decoded_boxes[pos_mask]       # (num_pos, 4)
            pos_box_gt  = box_targets[pos_mask]         # (num_pos, 4)

            # Clamp decoded boxes to valid image range to prevent
            # CIoU producing extreme / NaN values
            pos_decoded = pos_decoded.clamp(min=0.0, max=640.0)
            pos_box_gt  = pos_box_gt.clamp(min=0.0, max=640.0)

            # --- box regression loss (CIoU) ---
            box_loss = self._ciou_loss(pos_decoded, pos_box_gt)
            if torch.isfinite(box_loss):
                total_box_loss = total_box_loss + box_loss

            # --- classification loss (multi-class only) ---
            if self.num_classes > 1:
                cls_logits_r = cls_logits.view(B, self.num_anchors, self.num_classes, H, W)
                cls_logits_r = cls_logits_r.permute(0, 1, 3, 4, 2)  # (B, A, H, W, C)
                pos_cls_logits = cls_logits_r[pos_mask]              # (num_pos, C)
                pos_cls_targets = cls_targets[pos_mask]              # (num_pos,)

                cls_onehot = F.one_hot(pos_cls_targets.long(), self.num_classes).float()
                if self.label_smoothing > 0:
                    cls_onehot = cls_onehot * (1 - self.label_smoothing) + \
                                 self.label_smoothing / self.num_classes

                cls_loss = self.bce_cls(pos_cls_logits, cls_onehot)
                total_cls_loss = total_cls_loss + cls_loss

        loss = (self.box_weight * total_box_loss +
                self.obj_weight * total_obj_loss +
                self.cls_weight * total_cls_loss)

        # Guard against NaN
        if not torch.isfinite(loss):
            loss = torch.tensor(0.0, device=device, requires_grad=True)

        return {
            'loss': loss,
            'box_loss': total_box_loss.detach(),
            'obj_loss': total_obj_loss.detach(),
            'cls_loss': total_cls_loss.detach(),
            'num_pos': num_pos_total,
        }

    # ------------------------------------------------------------------
    # Decode raw regression predictions → xyxy (differentiable)
    # ------------------------------------------------------------------
    def _decode_raw_boxes(self, reg_pred, H, W, stride, anchors, device):
        """
        Decode raw regression predictions to xyxy pixel coordinates.

        Args:
            reg_pred: (B, A*4, H, W)  raw network output
            H, W:     spatial dims of this feature map
            stride:   feature-map stride (8 / 16 / 32)
            anchors:  (A, 2) anchor [w, h] in pixels
            device:   target device

        Returns:
            boxes: (B, A, H, W, 4) decoded xyxy boxes
        """
        B = reg_pred.shape[0]
        A = anchors.shape[0]
        anchors = anchors.to(device)

        # Reshape: (B, A, 4, H, W) → (B, A, H, W, 4)
        reg = reg_pred.view(B, A, 4, H, W).permute(0, 1, 3, 4, 2)

        # Grid coordinates
        yv, xv = torch.meshgrid(
            torch.arange(H, device=device, dtype=torch.float32),
            torch.arange(W, device=device, dtype=torch.float32),
            indexing='ij',
        )
        # shapes broadcast to (1, 1, H, W)
        grid_x = xv.unsqueeze(0).unsqueeze(0)
        grid_y = yv.unsqueeze(0).unsqueeze(0)

        # Center
        cx = (grid_x + torch.sigmoid(reg[..., 0])) * stride
        cy = (grid_y + torch.sigmoid(reg[..., 1])) * stride

        # Size
        aw = anchors[:, 0].view(1, A, 1, 1)
        ah = anchors[:, 1].view(1, A, 1, 1)
        w = aw * torch.exp(reg[..., 2].clamp(-5.0, 5.0))
        h = ah * torch.exp(reg[..., 3].clamp(-5.0, 5.0))

        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2

        return torch.stack([x1, y1, x2, y2], dim=-1)  # (B, A, H, W, 4)

    # ------------------------------------------------------------------
    # Fallback: loss from post-NMS predictions (simpler, less accurate)
    # ------------------------------------------------------------------
    def _compute_loss_from_predictions(self, predictions, targets):
        device = targets['bboxes'].device

        # predictions may be tensors or lists
        if isinstance(predictions.get('boxes'), list):
            pred_boxes_list = predictions['boxes']
            pred_conf_list = predictions['conf']
        else:
            pred_boxes_list = predictions['boxes']
            pred_conf_list = predictions['conf']

        gt_boxes  = targets['bboxes']
        num_boxes = targets['num_boxes']
        B = gt_boxes.shape[0]

        total_loss = torch.tensor(0.0, device=device, requires_grad=True)

        for b in range(B):
            n_gt = num_boxes[b].item()
            if n_gt == 0:
                continue

            gt = gt_boxes[b, :n_gt]

            if isinstance(pred_boxes_list, list):
                pred = pred_boxes_list[b]
            else:
                pred = pred_boxes_list[b]

            if pred.shape[0] == 0 or gt.shape[0] == 0:
                continue

            ious = box_iou(pred, gt)
            best_pred_iou, best_pred_idx = ious.max(dim=0)
            matched_pred = pred[best_pred_idx]
            box_loss = 1.0 - self._compute_ciou(matched_pred, gt).mean()
            if torch.isfinite(box_loss):
                total_loss = total_loss + box_loss

        total_loss = total_loss / max(B, 1)

        return {
            'loss': total_loss,
            'box_loss': total_loss.detach(),
            'obj_loss': torch.tensor(0.0, device=device),
            'cls_loss': torch.tensor(0.0, device=device),
            'num_pos': 0,
        }

    # ------------------------------------------------------------------
    # Build GT targets for a single scale
    # ------------------------------------------------------------------
    def _build_targets(self, targets, H, W, stride, num_anchors, device):
        B = targets['bboxes'].shape[0]

        obj_targets = torch.zeros(B, num_anchors, H, W, device=device)
        box_targets = torch.zeros(B, num_anchors, H, W, 4, device=device)
        cls_targets = torch.zeros(B, num_anchors, H, W, dtype=torch.long, device=device)
        pos_mask    = torch.zeros(B, num_anchors, H, W, dtype=torch.bool, device=device)

        for b in range(B):
            n_gt = targets['num_boxes'][b].item()
            if n_gt == 0:
                continue

            gt_boxes  = targets['bboxes'][b, :n_gt]   # (n_gt, 4) xyxy
            gt_labels = targets['labels'][b, :n_gt]    # (n_gt,)

            # Center of each GT box in grid coordinates
            cx = (gt_boxes[:, 0] + gt_boxes[:, 2]) / 2 / stride
            cy = (gt_boxes[:, 1] + gt_boxes[:, 3]) / 2 / stride

            gx = cx.long().clamp(0, W - 1)
            gy = cy.long().clamp(0, H - 1)

            for i in range(n_gt):
                for a in range(num_anchors):
                    obj_targets[b, a, gy[i], gx[i]] = 1.0
                    box_targets[b, a, gy[i], gx[i]] = gt_boxes[i]
                    cls_targets[b, a, gy[i], gx[i]] = gt_labels[i]
                    pos_mask[b, a, gy[i], gx[i]]    = True

        return obj_targets, box_targets, cls_targets, pos_mask

    # ------------------------------------------------------------------
    # CIoU loss
    # ------------------------------------------------------------------
    def _ciou_loss(self, pred, target):
        ciou = self._compute_ciou(pred, target)
        return (1.0 - ciou).mean()

    def _compute_ciou(self, box1, box2, eps=1e-7):
        """Compute CIoU between paired boxes (both in xyxy)."""
        # Ensure valid boxes (x2 > x1, y2 > y1)
        b1_x1, b1_y1 = box1[:, 0], box1[:, 1]
        b1_x2, b1_y2 = box1[:, 2], box1[:, 3]
        b2_x1, b2_y1 = box2[:, 0], box2[:, 1]
        b2_x2, b2_y2 = box2[:, 2], box2[:, 3]

        # Intersection
        inter_x1 = torch.max(b1_x1, b2_x1)
        inter_y1 = torch.max(b1_y1, b2_y1)
        inter_x2 = torch.min(b1_x2, b2_x2)
        inter_y2 = torch.min(b1_y2, b2_y2)
        inter_area = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)

        # Areas
        area1 = (b1_x2 - b1_x1).clamp(min=0) * (b1_y2 - b1_y1).clamp(min=0)
        area2 = (b2_x2 - b2_x1).clamp(min=0) * (b2_y2 - b2_y1).clamp(min=0)
        union = area1 + area2 - inter_area + eps

        iou = inter_area / union

        # Enclosing box
        enc_x1 = torch.min(b1_x1, b2_x1)
        enc_y1 = torch.min(b1_y1, b2_y1)
        enc_x2 = torch.max(b1_x2, b2_x2)
        enc_y2 = torch.max(b1_y2, b2_y2)

        c2 = (enc_x2 - enc_x1) ** 2 + (enc_y2 - enc_y1) ** 2 + eps

        # Center distance
        cx1 = (b1_x1 + b1_x2) / 2
        cy1 = (b1_y1 + b1_y2) / 2
        cx2 = (b2_x1 + b2_x2) / 2
        cy2 = (b2_y1 + b2_y2) / 2
        rho2 = (cx1 - cx2) ** 2 + (cy1 - cy2) ** 2

        # Aspect ratio penalty
        w1 = (b1_x2 - b1_x1).clamp(min=eps)
        h1 = (b1_y2 - b1_y1).clamp(min=eps)
        w2 = (b2_x2 - b2_x1).clamp(min=eps)
        h2 = (b2_y2 - b2_y1).clamp(min=eps)

        v = (4.0 / (torch.pi ** 2)) * (torch.atan(w2 / h2) - torch.atan(w1 / h1)).pow(2)

        with torch.no_grad():
            alpha = v / (1.0 - iou + v + eps)

        ciou = iou - rho2 / c2 - alpha * v

        return ciou.clamp(-1.0, 1.0)
