"""Boxes on the grid and the attention block, against cases worked out by hand."""

import io
import math

import onnx
import pytest
import torch
from onnx import numpy_helper
from torch import fx, nn

from ly26 import boxes
from ly26.attention import PartialAttention

# The box of the hand cases. From the cell middle (2.5, 1.5) it reaches 1 to the left, 0.5 up,
# 3 to the right and 1.5 down, so it is 4 wide and 2 high.
CELL = torch.tensor([[2.5, 1.5]])
DISTANCES = torch.tensor([[1.0, 0.5, 3.0, 1.5]])
CORNERS = torch.tensor([[1.5, 1.0, 5.5, 3.0]])

# The same box turned: cosine, sine, x and y of its middle. From the cell middle that is
# 0.5 (3 - 1) = 1 along the box and 0.5 (1.5 - 0.5) = 0.5 across it.
TURNS = [
    (1.0, 0.0, 3.5, 2.0),  # not turned: 2.5 + 1 and 1.5 + 0.5
    (0.0, 1.0, 2.0, 2.5),  # a quarter turn: 2.5 - 0.5 and 1.5 + 1
    (0.6, 0.8, 2.7, 2.6),  # 2.5 + 0.6 - 0.4 and 1.5 + 0.8 + 0.3
]


def copying_block() -> PartialAttention:
    """Eight channels. The first and last convolution copy, all other weights are zero."""
    block = PartialAttention(8, act_type="relu").eval().requires_grad_(False)
    for layer in block.modules():
        if isinstance(layer, nn.Conv2d):
            nn.init.zeros_(layer.weight)
        elif isinstance(layer, nn.BatchNorm2d):
            layer.running_var.fill_(1 - layer.eps)  # so that it divides by 1
    nn.init.dirac_(block.in_proj.conv.weight)
    nn.init.dirac_(block.out_proj.conv.weight)
    return block


def test_cell_centers_by_hand() -> None:
    centers, strides = boxes.cell_centers([(2, 3), (1, 1)], [8, 16])
    first_row = [[0.5, 0.5], [1.5, 0.5], [2.5, 0.5]]
    second_row = [[0.5, 1.5], [1.5, 1.5], [2.5, 1.5]]
    assert centers.tolist() == first_row + second_row + [[0.5, 0.5]]
    assert strides.tolist() == [[8.0]] * 6 + [[16.0]]


def test_cell_centers_follow_device_and_dtype() -> None:
    for tensor in boxes.cell_centers([(2, 3)], [8], device="meta", dtype=torch.float16):
        assert tensor.device.type == "meta"
        assert tensor.dtype == torch.float16


def test_corners_by_hand() -> None:
    assert torch.equal(boxes.boxes_from_distances(DISTANCES, CELL), CORNERS)
    assert torch.equal(boxes.boxes_from_distances(DISTANCES, CELL, scale=8), CORNERS * 8)
    assert torch.equal(boxes.boxes_from_distances(DISTANCES.T, CELL.T, dim=0), CORNERS.T)


def test_negative_distance_by_hand() -> None:
    # The box starts 1 to the right of the cell middle and ends 2 to the right of it.
    distances = torch.tensor([[-1.0, 0.0, 2.0, 1.0]])
    corners = torch.tensor([[3.5, 1.5, 4.5, 2.5]])
    assert torch.equal(boxes.boxes_from_distances(distances, CELL), corners)
    assert torch.equal(boxes.distances_from_boxes(corners, CELL), distances)


def test_first_corner_is_finished_before_the_second() -> None:
    """The exported network needs this order. The values cannot show it, the operations can."""
    graph = fx.symbolic_trace(boxes.boxes_from_distances).graph
    steps = [node.target.__name__ for node in graph.nodes if node.op == "call_function"]
    assert steps == ["sub", "mul", "add", "mul", "cat"]


def test_distances_from_boxes_by_hand() -> None:
    assert torch.equal(boxes.distances_from_boxes(CORNERS, CELL), DISTANCES)


@pytest.mark.parametrize("cos, sin, x, y", TURNS)
def test_turned_box_by_hand(cos: float, sin: float, x: float, y: float) -> None:
    angle_and_stride = [torch.tensor([[number]]) for number in (cos, sin, 8.0)]
    got = boxes.rotated_boxes_from_distances(
        DISTANCES, *angle_and_stride[:2], CELL, angle_and_stride[2]
    )
    expected = torch.tensor([[8 * x, 8 * y, 8 * 4.0, 8 * 2.0]])
    torch.testing.assert_close(torch.cat(got, dim=-1), expected)


@pytest.mark.parametrize("cos, sin, x, y", TURNS)
def test_distances_from_turned_box_by_hand(cos: float, sin: float, x: float, y: float) -> None:
    box = [torch.tensor([number]) for number in (x, y, 4.0, 2.0, cos, sin)]
    torch.testing.assert_close(boxes.distances_from_rotated_boxes(*box, CELL), DISTANCES)


def test_shortest_side_of_a_turned_box_by_hand() -> None:
    # Left plus right is -1 and top plus bottom is 0. Both sides become 0.001 cells of 8 pixels.
    # The middle still moves by 0.5 (1 + 2) = 1.5 to the right: (2.5 + 1.5) 8 = 32.
    distances = torch.tensor([[-2.0, 0.0, 1.0, 0.0]])
    cos, sin, stride = torch.tensor([[1.0]]), torch.tensor([[0.0]]), torch.tensor([[8.0]])
    got = boxes.rotated_boxes_from_distances(distances, cos, sin, CELL, stride)
    expected = torch.tensor([[32.0, 12.0, 0.008, 0.008]])
    torch.testing.assert_close(torch.cat(got, dim=-1), expected)


@pytest.mark.parametrize(
    "channels, value_size, key_size",
    [
        (8, 1, 16),
        (256, 32, 16),  # half of 32 is already a multiple of 16
        (264, 33, 16),  # half of 33 is 16, the remainder is dropped
        (272, 34, 32),  # half of 34 is 17, and that rounds up to 32
        (544, 68, 48),
    ],
)
def test_head_sizes_by_hand(channels: int, value_size: int, key_size: int) -> None:
    block = PartialAttention(channels)
    assert block.qkv_proj.conv.out_channels == 4 * (key_size + key_size + value_size)


def test_channel_halves_export_as_one_fixed_split() -> None:
    file = io.BytesIO()
    torch.onnx.export(
        PartialAttention(16).eval(),
        (torch.randn(1, 16, 6, 8),),
        file,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    graph = onnx.load_from_string(file.getvalue()).graph
    assert {"Shape", "Gather", "Div", "Slice"}.isdisjoint(node.op_type for node in graph.node)

    constants = {tensor.name: tensor for tensor in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant":
            constants[node.output[0]] = node.attribute[0].t
    splits = [node.input[1] for node in graph.node if node.op_type == "Split"]
    sizes = [numpy_helper.to_array(constants[name]).tolist() for name in splits]
    # The channel halves, then queries, keys and values.
    assert sizes == [[8, 8], [16, 16, 2]]


def test_channels_must_be_divisible_by_8() -> None:
    with pytest.raises(ValueError, match="divisible by 8"):
        PartialAttention(60)


def test_attention_by_hand() -> None:
    """Two positions. In the first head the query is 1, and key and value copy the input."""
    block = copying_block()
    nn.init.dirac_(block.attn_proj.conv.weight)
    # The first head has channels 0 to 15 for queries, 16 to 31 for keys and 32 for the value.
    block.qkv_proj.bn.bias[0] = 1
    block.qkv_proj.conv.weight[[16, 32], 0] = 1

    x = torch.ones(1, 8, 1, 2)
    x[0, 4, 0] = torch.tensor([0.0, 4 * math.log(3)])  # first channel of the second half
    # The scores are 0 and 4 ln 3 / sqrt(16) = ln 3, so the weights are 1/4 and 3/4. Both
    # positions gather 3/4 of 4 ln 3, which is 3 ln 3.
    expected = x.clone()
    expected[0, 4] += 3 * math.log(3)
    torch.testing.assert_close(block(x), expected)


def test_position_and_mlp_by_hand() -> None:
    """A single 1 in the middle of 3 x 3 positions."""
    block = copying_block()
    block.pos_embed.conv.weight.fill_(1)  # the sum of the 3 x 3 positions around each one
    nn.init.dirac_(block.mlp[0].conv.weight)
    nn.init.dirac_(block.mlp[1].conv.weight)

    x = torch.zeros(1, 8, 3, 3)
    x[0, 4, 1, 1] = 1
    # Every sum is 1. Added to the input, that gives 1 everywhere and 2 in the middle. The mlp
    # copies, so adding its output doubles all of it.
    expected = torch.zeros(1, 8, 3, 3)
    expected[0, 4] = 2
    expected[0, 4, 1, 1] = 4
    torch.testing.assert_close(block(x), expected)


def test_images_of_a_batch_stay_apart() -> None:
    torch.manual_seed(0)
    block = PartialAttention(16).eval()
    batch = torch.randn(3, 16, 4, 6)
    one_by_one = torch.cat([block(image) for image in batch.split(1)])
    torch.testing.assert_close(block(batch), one_by_one)
    torch.testing.assert_close(block(batch.to(memory_format=torch.channels_last)), one_by_one)


def test_every_weight_gets_a_gradient() -> None:
    block = PartialAttention(16)
    block(torch.randn(2, 16, 5, 3)).square().sum().backward()
    assert all(weight.grad is not None for weight in block.parameters())
