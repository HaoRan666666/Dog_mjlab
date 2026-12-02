# Depth components notice

The depth camera, depth preprocessing and visual-stairs encoder incorporate material from RoboParty's [P-BFM source at commit 2aa985ac50162e446532d1e7231f81902c221e49](https://github.com/Roboparty/P-BFM/tree/2aa985ac50162e446532d1e7231f81902c221e49). The original files are `pbfm/perception/depth_camera.py`, `pbfm/perception/instinct_direct_depth.py` and `pbfm/agents/nn_models.py`. The depth module records UFO-rp1 at commit `8c364e1001734097aac58e5033a1b5076925d3c5` as an earlier reference.

Local changes include the MJLab and Go2 integration, configurable noise and frame history, selective environment resets, and adapting the shared frame encoder and GRU to the stairs Actor and its export path.

The adapted components are licensed under CC BY-NC 4.0. The [complete license text](Depth-Components-LICENSE.txt) includes the warranty disclaimer.
