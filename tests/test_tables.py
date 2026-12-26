"""Cells of the paper on training conditions and downstream use follow from the released files."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import export_table  # noqa: E402
import fusion_table  # noqa: E402
import pose_table  # noqa: E402
import training_table  # noqa: E402


def test_training():
    data = training_table.load()

    def cells(*condition):
        return [training_table.text(*cell) for cell in training_table.level_and_slope(data, *condition)]

    assert cells("cut3r", "released", "scannet", "training") == ["1.06 [1.03, 1.08]", "1.03 [0.99, 1.08]"]
    assert cells("cut3r", "released", "scannet", "unseen") == ["2.88 [2.68, 3.12]", "0.68 [0.60, 0.75]"]
    assert cells("monst3r", "ten more epochs", "pointodyssey", "unseen") == ["2.75 [2.19, 3.38]", "0.65 [0.56, 0.73]"]
    assert cells("dust3r", "released", "blendedmvs", "training", "training", "redistributed")[0] == "1.60 [1.53, 1.68]"
    assert cells("dust3r", "released", "co3dv2", "training") == ["2.61 [2.47, 2.76]", "0.66 [0.61, 0.71]"]
    assert cells("mast3r", "released", "co3dv2", "training") == ["2.23 [2.11, 2.36]", "0.67 [0.62, 0.72]"]


def test_fusion():
    cases = fusion_table.load()

    def cells(*case):
        return [round(cell[0], 1) for cell in fusion_table.fused_errors(cases[case]).values()]

    assert cells("MASt3R", "UniDepth v2", "TUM") == [139.9, 96.1, 96.0, 135.0, 94.6, 93.4, 93.8, 93.6, 93.1, 89.4]
    assert cells("eight models", "stereo", "KITTI") == [92.7, 88.0, 89.4, 90.8, 84.4, 84.2, 84.4, 84.5, 84.0, 83.9]
    _, low, high = fusion_table.fused_errors(cases["MASt3R", "DUSt3R", "ETH3D"])["rms_scalar"]
    assert low < 100 < high
    assert fusion_table.clear_cases(cases.values(), "rms_scalar", "native", seed=0) == (9, 1)


def test_export():
    table = export_table.load()
    eth3d = export_table.summary(table, "eth3d")
    assert [round(x, 3) for x in eth3d["native"]] == [0.693, 0.348, 0.288]
    assert round(eth3d["random share"][0], 3) == 0.651
    assert round(eth3d["perfect filter"][1], 3) == 0.877
    vggt = export_table.model_summary(table, "vggt", "tum")
    assert [round(x, 3) for x in vggt[:5]] == [0.785, 0.413, 0.333, 0.785, 0.398]


def test_pose():
    blocks = pose_table.load()

    def cell(block, system, a, b):
        values = blocks[block][system]
        return pose_table.text(*pose_table.difference(values[a], values[b]))

    vggt = blocks["mpsfm", None]["VGGT, ETH3D"]
    assert [round(vggt[u].mean(), 3) for u in pose_table.MAIN] == [0.633, 0.584, 0.631]
    assert round(vggt["calibrated_x1024"].mean(), 3) == 0.524
    mean = blocks["mpsfm", None]["mean of the models, ETH3D"]
    assert pose_table.text(*pose_table.difference(mean["calibrated_x1024"], mean["calibrated"])) == "-0.082 [-0.122, -0.049]"
    assert pose_table.text(*pose_table.difference(mean["calibrated_x3.33"], mean["calibrated"])) == "-0.016 [-0.034, -0.001]"
    assert cell(("mpsfm", None), "VGGT, ETH3D", "calibrated", "native") == "0.047 [0.026, 0.069]"
    assert cell(("mpsfm", 1), "MASt3R, ETH3D", "native", "no_confidence") == "-0.006 [-0.026, 0.012]"
    assert cell(("mpsfm_own_configuration", None), "MASt3R, ETH3D", "native", "no_confidence") == "0.029 [0.006, 0.055]"
    assert cell(("global_alignment", None), "DUSt3R, TUM", "native", "no_confidence") == "0.044 [0.026, 0.063]"
