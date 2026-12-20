# Semester project proposal: MR verification → Franka Duo

One-page proposal (CVG, Prof. Pollefeys; supervisor Chenyangguang Zhang), the follow-up of the Mixed Reality course
project. The course report lives in `ORP-paper`.

- `main.tex`: the proposal. Build: `latexmk -pdf main.tex`.
- `figure.tex`: Figure 1 (TikZ), compiled with `main.tex` via `\includestandalone`, so edits show on Overleaf
  directly. Labels and arrows are placed in coordinates normalised to each image (0,0 bottom left, 1,1 top right).
- `headset_move.jpg`: the headset frame from the demo-day poster. `robot_view.jpg`: the rendered FR3 Duo head-camera
  view with the app overlays.
- `render/`: how `robot_view.jpg` was made (Blender Cycles, FR3 + Franka Hand meshes from
  [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), Apache 2.0). `scene_ik.py` → `q.json`,
  then `MENAGERIE=<clone> blender -b --python render/scene.py -- render/out 128`, then
  `python3 render/composite.py render/out robot_view.png` and crop to 2000×1080 from the top.

## Overleaf

New Project → Import from GitHub → this repo (GitHub sync needs Overleaf premium; it syncs the `main` branch).
`main.tex` is the main document.
