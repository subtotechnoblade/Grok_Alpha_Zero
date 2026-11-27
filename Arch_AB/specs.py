BASE = dict(blocks=5, filters=128, gp=(1, 3), act="relu")

SPECS = {
    "base_5x128": BASE,
    "wall_5x128": dict(BASE, wall_planes=True),
    "mish_5x128": dict(BASE, act="mish"),
    "swish_5x128": dict(BASE, act="swish"),
    "se_5x128": dict(BASE, se=True),
    "rep_5x128": dict(BASE, rep=True),
    "res_6x128": dict(BASE, blocks=6),
    "res_7x128": dict(BASE, blocks=7, gp=(1, 4)),
    "res_6x112": dict(BASE, blocks=6, filters=112),
    "res_7x112": dict(BASE, blocks=7, filters=112, gp=(1, 4)),
    "res_8x96": dict(BASE, blocks=8, filters=96, gp=(2, 5)),
    "res_10x96": dict(BASE, blocks=10, filters=96, gp=(2, 5, 8)),
    "nbt_3x128": dict(BASE, block="nbt", blocks=3, inner=64, gp=(1,)),
    "nbt_4x128": dict(BASE, block="nbt", blocks=4, inner=64, gp=(1, 3)),
    "nbt_5x128": dict(BASE, block="nbt", blocks=5, inner=64, gp=(1, 3)),
    "nbt_6x128": dict(BASE, block="nbt", blocks=6, inner=64, gp=(1, 4)),
    "base_5x128_fp16in": dict(BASE, input_fp16=True),
    "res_7x128_fp16in": dict(BASE, blocks=7, gp=(1, 4), input_fp16=True),
    "wall_5x128_fp16in": dict(BASE, wall_planes=True, input_fp16=True),
    "res_8x128": dict(BASE, blocks=8, gp=(2, 5)),
    "res_9x128": dict(BASE, blocks=9, gp=(2, 5, 8)),
    "nbt_7x128": dict(BASE, block="nbt", blocks=7, inner=64, gp=(1, 4)),
    "mish_7x128": dict(BASE, blocks=7, gp=(1, 4), act="mish"),
    "se_7x128": dict(BASE, blocks=7, gp=(1, 4), se=True),
    "wall_7x128": dict(BASE, blocks=7, gp=(1, 4), wall_planes=True),
    "wdl_5x128": dict(BASE, wdl=True),
}


def get_spec(name):
    if name.endswith("_i8in"):
        return dict(SPECS[name.removesuffix("_i8in")], input_dtype="int8")
    if name.endswith("_u8in"):
        return dict(SPECS[name.removesuffix("_u8in")], input_dtype="uint8")
    return SPECS[name]
