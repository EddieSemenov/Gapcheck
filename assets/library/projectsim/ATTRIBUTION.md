# Licence and attribution

The objects in this folder are adapted from **projectsim SimReady Assets** by **projectsim by Kaedim**,
licensed under **CC BY 4.0**. See the [full licence](LICENSE).

Source: https://huggingface.co/datasets/projectsim/simready-assets
(commit `8a5930e0fc4abb6cb7cd2dcf3fcd0e01d67dc2f2`).
Licence: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

Objects taken: `articulated_desk_lamp`, `hinged_pencil_case`, `laptop_computer`, `mug`, `over_ear_headphones`,
`stapler`.

Changes: converted from OpenUSD to STL by `src/parol6_manipulation/scene/library.py`. Meshes are merged per material
colour and decimated, textures are dropped, joints are frozen at their default pose, and the collision shapes
are replaced by convex hulls. Each object's `asset.json` records its source URL and the checksum of the USD file
it was converted from.

> Objects by projectsim by Kaedim, https://huggingface.co/datasets/projectsim/simready-assets,
> CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. Changes: converted to STL as described above.
