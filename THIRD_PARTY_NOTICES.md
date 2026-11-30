# Third-party notices

blinkReactor contains code derived from the projects below. Their MIT Licenses are reproduced here, as they require.

## BlinkMimic

The world-model trainer, the simulator wrapper, the networks and optimizers (Muon, fused rotation products), and parts of
`tools/` and `scripts/` are derived from [BlinkMimic](https://github.com/fuyichen0725/blinkmimic) by Fuyi Chen,
used under its MIT License:

```
MIT License

Copyright (c) 2026 Fuyi Chen

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## supermimic_vibed

BlinkMimic and InstantTrack, and through them blinkReactor, build on
[supermimic_vibed](https://github.com/zita-ch/supermimic_vibed), an unofficial reimplementation of SuperMimic by Chong
Zhang (mjlab port). Portions of `src/blinkreactor/` and `tools/` are derived from it and are used under its MIT
License:

```
MIT License

Copyright (c) 2026 ETH Zurich, Chong Zhang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## InstantTrack

The training loop (policy EMA, CUDA graphs, overlapped CUDA streams, batched goal encoding, the active evaluation
sweep, policy learning-rate annealing) comes from [InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack)
(MIT License).

## Dependencies and data (not redistributed)

- [mjlab](https://github.com/mujocolab/mjlab), [MuJoCo](https://github.com/google-deepmind/mujoco),
  [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) and [NVIDIA Warp](https://github.com/NVIDIA/warp)
  (Apache-2.0), [PyTorch](https://pytorch.org) (BSD-3-Clause), SciPy, joblib, matplotlib and Pillow are installed as
  dependencies under their own licenses.
- The Unitree G1 description (BSD-3-Clause) is downloaded by `tools/download_data.sh`.
- AMASS and SMPL-X (non-commercial research licenses), BONES-SEED (Bones Studio license) and LAFAN1 (CC BY-NC-ND 4.0)
  are obtained from their owners and are not part of this repository. Files derived from them (checkpoints, videos,
  GIFs, including `media/reactor_hero.gif`) are not covered by this repository's MIT License.
