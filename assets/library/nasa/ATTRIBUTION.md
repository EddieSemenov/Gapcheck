# Source and credit

The objects in this folder are adapted from [NASA 3D Resources](https://github.com/nasa/NASA-3D-Resources).
That repository states its assets are "free and without copyright" and points to NASA's media usage guidelines:
https://www.nasa.gov/nasa-brand-center/images-and-media/. NASA asks to be acknowledged as the source, and its
insignia and logotype are not free to use.

| Folder | Model | Source |
|---|---|---|
| `saturn_v` | Saturn V | https://github.com/nasa/NASA-3D-Resources/tree/master/3D%20Models/Saturn%20V |

> Saturn V model courtesy of NASA (NASA 3D Resources). Use of this model does not imply NASA endorsement.

Changes: converted from GLB to STL by `src/parol6_manipulation/scene/library.py`. The model is scaled to 0.75 m tall,
meshes are merged per material colour and decimated, and convex hulls are added for collision. The source
file's textures are not included here, so no NASA insignia or logotype is redistributed.
