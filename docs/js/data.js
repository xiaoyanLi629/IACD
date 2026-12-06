// Static facts used by the layer stack. Every statement here is taken from the camera-ready paper
// (section numbers in comments); nothing is a result of this page.

// Eight scenes = the eight columns of the paper's Fig. 3 (Poppy columns 1-4, VisDrone columns 5-8).
// `pins` are positions of "x" markers in the blind-spot panel (row c), read off the figure as fractions of
// the panel width (u) and height (v). The caption of Fig. 3 says an "x" marks the centre of a baseline false negative.
export const SCENES = [
  { id: 'poppy1',    label: 'Poppy 1',    col: 1, pins: [[0.31, 0.26], [0.71, 0.32], [0.357, 0.448]] },
  { id: 'poppy2',    label: 'Poppy 2',    col: 2, pins: [[0.145, 0.244]] },
  { id: 'poppy3',    label: 'Poppy 3',    col: 3, pins: [[0.325, 0.78]] },
  { id: 'poppy4',    label: 'Poppy 4',    col: 4, pins: [[0.22, 0.39], [0.62, 0.65]] },
  { id: 'visdrone1', label: 'VisDrone 1', col: 5, pins: [[0.41, 0.515], [0.44, 0.94]] },
  { id: 'visdrone2', label: 'VisDrone 2', col: 6, pins: [[0.07, 0.56], [0.537, 0.758]] },
  { id: 'visdrone3', label: 'VisDrone 3', col: 7, pins: [[0.73, 0.535], [0.675, 0.655]] },
  { id: 'visdrone4', label: 'VisDrone 4', col: 8, pins: [[0.37, 0.67], [0.18, 0.775]] },
];
export const DEFAULT_SCENE = 2; // Poppy 3

// Bottom (input) to top (output). `y` is the height of the plane when the stack is fully spread.
// kind 'real'      = a crop of the paper's Fig. 3 (row letter in `row`)
// kind 'schematic' = drawn here from the paper's equations; the paper has no image of it for this scene
export const LAYERS = [
  {
    id: 'image', y: 0, kind: 'real', row: 'a', role: 'Seeker', name: 'Image and first pass', short: 'Image and first pass',
    src: 'Fig. 3a', hue: null,
    desc: 'The Seeker, a frozen YOLOv11m, looks once and judges only by appearance. Cyan boxes are its detections, green boxes the ground-truth targets it found, yellow dashed boxes the ground-truth targets it missed (false negatives).',
    eq: '',
    key: [['#37d6e8', 'baseline detection'], ['#3ddc84', 'ground truth found'], ['#ffd23d', 'missed target']],
  },
  {
    id: 'cover', y: 1.0, kind: 'schematic', role: 'Seeker', name: 'Seeker coverage D', short: 'Seeker coverage D',
    src: 'Eq. 2 and Fig. 2', hue: null,
    desc: 'Where the Seeker has already looked: its detections with confidence 0.25 or more, spread with a Gaussian (sigma 2.0) on an 80 by 80 grid. The paper draws a small example of D in Fig. 2 but no D for this scene, so this plane is a sketch.',
    eq: 'D = Gaussian-smoothed heatmap of detections, 1 &times; 80 &times; 80',
    key: [],
  },
  {
    id: 'texture', y: 1.95, kind: 'schematic', role: 'Hider', name: 'Texture branch', short: 'Texture branch',
    src: 'Section 3.3', hue: '--dti-x',
    desc: 'Dilated 3 by 3 convolutions (dilation 1, 2 and 4) read texture complexity at several scales, which the paper associates with effective camouflage. The paper gives the branch&rsquo;s architecture but shows no image of S<sub>t</sub>.',
    eq: 'S<sub>t</sub> &isin; [0, 1]<sup>1&times;80&times;80</sup>',
    key: [],
  },
  {
    id: 'edge', y: 2.3, kind: 'schematic', role: 'Hider', name: 'Edge branch', short: 'Edge branch',
    src: 'Section 3.3', hue: '--dti-y',
    desc: 'Plain 3 by 3 convolutions look for regions with a lot of edge clutter, where boundaries are easy to confuse. The paper shows no image of S<sub>e</sub>.',
    eq: 'S<sub>e</sub> &isin; [0, 1]<sup>1&times;80&times;80</sup>',
    key: [],
  },
  {
    id: 'context', y: 2.65, kind: 'schematic', role: 'Hider', name: 'Semantic branch', short: 'Semantic branch',
    src: 'Section 3.3', hue: '--dti-z',
    desc: 'A local 3 by 3 path plus a globally pooled vector pick up semantic cues such as vegetation and shadow (the paper calls it the context branch). The paper shows no image of S<sub>c</sub>.',
    eq: 'S<sub>c</sub> &isin; [0, 1]<sup>1&times;80&times;80</sup>',
    key: [],
  },
  {
    id: 'suit', y: 3.5, kind: 'real', row: 'b', role: 'Hider', name: 'Suitability map S', short: 'Suitability S',
    src: 'Fig. 3b', hue: null, ramp: true,
    desc: 'How good each place is for hiding something: a weighted sum of the three branches, with the weights produced by a small network. The paper does not report the weights. Warm colours mean more suitable; the paper does not label the colour scale.',
    eq: 'S = w<sub>t</sub> S<sub>t</sub> + w<sub>e</sub> S<sub>e</sub> + w<sub>c</sub> S<sub>c</sub>',
    key: [],
  },
  {
    id: 'blind', y: 4.4, kind: 'real', row: 'c', role: 'Hider', name: 'Blind-spot map B', short: 'Blind-spot map B',
    src: 'Fig. 3c', hue: null, ramp: true,
    desc: 'High where suitability is high and the Seeker&rsquo;s coverage is low, mixed with a learned estimate. A cross marks the centre of a target the Seeker missed. During training the map is taught with Gaussian blobs at those missed centres.',
    eq: 'B = &lambda; B&#770; + (1 &minus; &lambda;) S &#8857; (1 &minus; D)',
    key: [['#ff4040', 'x: missed target']],
  },
  {
    id: 'amp', y: 5.3, kind: 'schematic', role: 'Gates', name: 'Amplified features', short: 'Amplified features',
    src: 'Eq. 3 and Section 3.4', hue: null,
    desc: 'Three attention gates rescale the Seeker&rsquo;s own neck features (P3, P4, P5) where B is high. The strength is capped at 0.10, so no feature grows by more than ten percent, and where B is near zero nothing changes. A sketch: the paper shows no feature maps.',
    eq: 'P&#771;<sub>k</sub> = P<sub>k</sub> &#8857; (1 + &alpha;<sub>k</sub> G<sub>k</sub> &#8857; B), &alpha;<sub>k</sub> &le; 0.10',
    key: [],
  },
  {
    id: 'second', y: 6.2, kind: 'real', row: 'd', role: 'Seeker', name: 'Second pass', short: 'Second pass',
    src: 'Fig. 3d', hue: null,
    desc: 'The frozen detection head runs again on the amplified features. Orange boxes are IACD detections, green marks missed targets that were recovered, red dashed boxes the targets still missed. Across the paper&rsquo;s eight examples it recovers 20 of 37 baseline misses (54 percent).',
    eq: '',
    key: [['#ff9a3d', 'IACD detection'], ['#2fbf8a', 'recovered'], ['#ff4d5e', 'still missed']],
  },
];
