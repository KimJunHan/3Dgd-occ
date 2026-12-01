# ProtoOcc (single-frame) + Coarse-to-Fine Semantic Grouping (CFSG).
#
# CFSG (COTR, CVPR 2024 / arXiv 2312.01919) adds K extra *training-only* query
# groups to the Prototype Query Decoder.  Each extra group re-uses the whole
# query set, but is supervised with the SAME voxel GT relabelled by a coarser
# semantic grouping, which forces the shared prototype features to stay
# separable at several semantic granularities.  The groups are not instantiated
# at eval time -> zero inference cost, unchanged state_dict / checkpoints.
#
# Reported gain in COTR: +1.17 mIoU (single-frame), +1.75 mIoU (multi-frame);
# plain query *replication* (no relabelling) ablates at -0.05, i.e. the gain
# comes from the relabelling and not from the extra capacity.
#
# Label space stays at 18 for every group: for group g with look-up table
# `lut_g` (length 18, values in 0..17) the GT becomes `gt_g = lut_g[gt]`, with
# the 255 ignore label preserved exactly.  `preprocess_gt` / `loss_single` /
# the assigner are reused unchanged; a coarse group simply has fewer distinct
# positive labels and the unused query slots become "no object".

_base_ = ['./ProtoOcc_1key.py']

# nuScenes / Occ3D label order:
#   0..10 = thing-ish classes, 11..16 = stuff classes
#           (11 driveable_surface, 12 other_flat, 13 sidewalk, 14 terrain,
#            15 manmade, 16 vegetation), 17 = free.
CFSG_GROUP_SPLIT = [
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1,  17],  # thing / stuff / free
    [0, 0, 1, 2, 0, 3, 4, 0, 0, 5, 0,  6, 6, 6, 6, 6, 6,  17],  # thing coarse-fine (less)
    [0, 1, 0, 0, 2, 0, 0, 3, 4, 0, 5,  6, 6, 6, 6, 6, 6,  17],  # thing coarse-fine (more)
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  1, 2, 3, 4, 5, 5,  17],  # stuff coarse-fine (less)
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  1, 2, 2, 2, 3, 4,  17],  # stuff coarse-fine (more)
]

model = dict(
    prototype_query_decoder=dict(
        cfsg_group_split=CFSG_GROUP_SPLIT,
        cfsg_loss_weight=1.0,
    ),
)
