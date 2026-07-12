import functools

import pytest
import torch
import torch.nn.functional as F

import ninetoothed
import ninetoothed.aot
import ninetoothed.generation
import tests.test_addmm as addmm
import tests.test_attention as attention
import tests.test_conv2d as conv2d
import tests.test_matmul as matmul
from ninetoothed import Tensor
from tests.utils import get_available_devices


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize(
    "dtype, ninetoothed_dtype", ((torch.bfloat16, ninetoothed.bfloat16),)
)
@pytest.mark.parametrize("size", (45327,))
@pytest.mark.parametrize("test_multi_device", (False, True))
def test_add(test_multi_device, size, dtype, device, ninetoothed_dtype):
    def _arrangement(input, other, output):
        def _arrange(tensor):
            return tensor.tile((256,))

        return _arrange(input), _arrange(other), _arrange(output)

    def _application(input, other, output):
        output = input + other  # noqa: F841

    tensors = tuple(Tensor(1, dtype=ninetoothed_dtype) for _ in range(3))
    caller = device
    kernel_name = f"add{_generate_kernel_name_suffix()}"
    output_dir = ninetoothed.generation.CACHE_DIR

    kernel = ninetoothed.make(
        _arrangement,
        _application,
        tensors,
        caller=caller,
        kernel_name=kernel_name,
        output_dir=output_dir,
    )

    shape = (size,)

    if test_multi_device:
        if torch.cuda.device_count() < 2:
            pytest.skip("multi-device testing requires at least 2 devices")

        devices = (f"{device}:0", f"{device}:1")
    else:
        devices = (device,)

    for device in devices:
        with torch.cuda.Stream(device=device):
            input = torch.randn(shape, dtype=dtype, device=device)
            other = torch.randn(shape, dtype=dtype, device=device)
            output = torch.empty_like(input)

            kernel(input, other, output)

            expected = torch.add(input, other)

            assert torch.allclose(output, expected)


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize(
    "dtype, ninetoothed_dtype, atol", ((torch.float16, ninetoothed.float16, 0.075),)
)
@pytest.mark.parametrize("k", (512,))
@pytest.mark.parametrize("n", (512,))
@pytest.mark.parametrize("m", (512,))
def test_addmm(m, n, k, dtype, device, ninetoothed_dtype, atol):
    arrangement = functools.partial(
        addmm.arrangement, BLOCK_SIZE_M=64, BLOCK_SIZE_N=64, BLOCK_SIZE_K=64
    )
    application = addmm.application
    tensors = tuple(
        Tensor(ndim, dtype=ninetoothed_dtype) for ndim in (2, 2, 2, 0, 0, 2)
    )
    caller = device
    kernel_name = f"addmm{_generate_kernel_name_suffix()}"
    output_dir = ninetoothed.generation.CACHE_DIR

    kernel = ninetoothed.make(
        arrangement,
        application,
        tensors,
        caller=caller,
        kernel_name=kernel_name,
        output_dir=output_dir,
    )

    input = torch.randn((m, n), dtype=dtype, device=device)
    mat1 = torch.randn((m, k), dtype=dtype, device=device)
    mat2 = torch.randn((k, n), dtype=dtype, device=device)
    beta = torch.randn((), dtype=dtype)
    alpha = torch.randn((), dtype=dtype)
    output = torch.empty(
        (mat1.shape[0], mat2.shape[1]), dtype=mat1.dtype, device=mat1.device
    )

    kernel(input, mat1, mat2, beta, alpha, output)

    expected = torch.addmm(input, mat1, mat2, beta=beta, alpha=alpha)
    assert torch.allclose(output, expected, atol=atol)


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize(
    "dtype, ninetoothed_dtype, rtol, atol",
    ((torch.float16, ninetoothed.float16, 0.01, 0.01),),
)
@pytest.mark.parametrize("emb_dim", (64,))
@pytest.mark.parametrize("seq_len", (1024,))
@pytest.mark.parametrize("num_heads", (4,))
@pytest.mark.parametrize("batch_size", (2,))
def test_attention(
    batch_size,
    num_heads,
    seq_len,
    emb_dim,
    dtype,
    device,
    ninetoothed_dtype,
    rtol,
    atol,
):
    arrangement = functools.partial(
        attention.arrangement, BLOCK_SIZE_M=64, BLOCK_SIZE_N=64
    )
    application = attention.application
    query_, key_, value_, output_ = tuple(
        Tensor(4, dtype=ninetoothed_dtype) for _ in range(4)
    )
    for tensor in (query_, key_, value_, output_):
        tensor.shape = tensor.shape[:-1] + (emb_dim,)
    is_causal_ = Tensor(0, constexpr=True, value=1)
    tensors = (query_, key_, value_, is_causal_, output_)
    caller = device
    kernel_name = f"attention{_generate_kernel_name_suffix()}"
    output_dir = ninetoothed.generation.CACHE_DIR

    kernel = ninetoothed.make(
        arrangement,
        application,
        tensors,
        caller=caller,
        kernel_name=kernel_name,
        output_dir=output_dir,
    )

    shape = (batch_size, num_heads, seq_len, emb_dim)

    query = torch.randn(shape, dtype=dtype, device=device)
    key = torch.randn(shape, dtype=dtype, device=device)
    value = torch.randn(shape, dtype=dtype, device=device)
    is_causal = torch.tensor(True)
    output = torch.empty(shape, dtype=dtype, device=device)

    kernel(query, key, value, is_causal, output)

    expected = F.scaled_dot_product_attention(
        query, key, value, is_causal=True, scale=1
    )

    assert torch.allclose(output, expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize(
    "dtype, ninetoothed_dtype", ((torch.float16, ninetoothed.float16),)
)
@pytest.mark.parametrize("k", (512,))
@pytest.mark.parametrize("n", (512,))
@pytest.mark.parametrize("m", (512,))
def test_matmul(m, n, k, dtype, device, ninetoothed_dtype):
    arrangement = functools.partial(
        matmul.arrangement, BLOCK_SIZE_M=64, BLOCK_SIZE_N=64, BLOCK_SIZE_K=64
    )
    application = matmul.application
    tensors = tuple(Tensor(2, dtype=ninetoothed_dtype) for _ in range(3))
    caller = device
    kernel_name = f"matmul{_generate_kernel_name_suffix()}"
    output_dir = ninetoothed.generation.CACHE_DIR

    kernel = ninetoothed.make(
        arrangement,
        application,
        tensors,
        caller=caller,
        kernel_name=kernel_name,
        output_dir=output_dir,
    )

    lhs = torch.randn((m, k), dtype=dtype, device=device)
    rhs = torch.randn((k, n), dtype=dtype, device=device)
    output = torch.empty((lhs.shape[0], rhs.shape[1]), dtype=dtype, device=device)

    kernel(lhs, rhs, output)

    expected = torch.matmul(lhs, rhs)

    assert torch.allclose(output, expected)


@pytest.mark.parametrize("constexpr_shapes", (False, True))
@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize(
    "dtype, ninetoothed_dtype, rtol, atol",
    ((torch.float16, ninetoothed.float16, 0.001, 0.001),),
)
@pytest.mark.parametrize("s", (3,))
@pytest.mark.parametrize("r", (3,))
@pytest.mark.parametrize("k", (512,))
@pytest.mark.parametrize("w", (16,))
@pytest.mark.parametrize("h", (16,))
@pytest.mark.parametrize("c", (64,))
@pytest.mark.parametrize("n", (4,))
@pytest.mark.parametrize("test_build", (False, True))
def test_conv2d(
    test_build,
    n,
    c,
    h,
    w,
    k,
    r,
    s,
    dtype,
    device,
    constexpr_shapes,
    ninetoothed_dtype,
    rtol,
    atol,
):
    if constexpr_shapes:
        sizes = {"n": n, "c": c, "h": h, "w": w, "k": k, "r": r, "s": s}
    else:
        sizes = {
            "n": None,
            "c": None,
            "h": None,
            "w": None,
            "k": None,
            "r": None,
            "s": None,
        }

    premake = functools.partial(conv2d.premake, **sizes, dtype=ninetoothed_dtype)

    caller = device
    kernel_name = f"conv2d{_generate_kernel_name_suffix()}"
    output_dir = ninetoothed.generation.CACHE_DIR

    if test_build:
        configs = (
            ((), {"block_size_m": 64, "block_size_n": 64, "block_size_k": 64}, {}),
            ((), {"block_size_m": 128, "block_size_n": 32, "block_size_k": 64}, {}),
        )

        kernel = ninetoothed.build(
            premake,
            configs,
            caller=caller,
            kernel_name=kernel_name,
            output_dir=output_dir,
        )
    else:
        arrangement, application, tensors = premake()

        kernel = ninetoothed.make(
            arrangement,
            application,
            tensors,
            caller=caller,
            kernel_name=kernel_name,
            output_dir=output_dir,
        )

    p = h - r + 1
    q = w - s + 1

    input = torch.randn(n, c, h, w, dtype=dtype, device=device)
    filter = torch.randn(k, c, r, s, dtype=dtype, device=device)
    output = torch.empty(n, k, p, q, dtype=dtype, device=device)

    if test_build:
        config = (*sizes.values(), ninetoothed_dtype) + tuple(configs[0][1].values())
    else:
        config = ()

    kernel(input, filter, output, *config)

    expected = F.conv2d(input, filter)

    assert torch.allclose(output, expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", get_available_devices())
def test_fp32_scalar(device):
    def _arrangement(input, scale, output):
        return input.tile((256,)), scale, output.tile((256,))

    def _application(input, scale, output):
        output = input * scale  # noqa: F841

    tensors = (
        Tensor(1, dtype=ninetoothed.float32),
        Tensor(0, dtype=ninetoothed.float32),
        Tensor(1, dtype=ninetoothed.float32),
    )

    caller = device
    kernel_name = f"fp32_scalar{_generate_kernel_name_suffix()}"
    output_dir = ninetoothed.generation.CACHE_DIR

    kernel = ninetoothed.make(
        _arrangement,
        _application,
        tensors,
        caller=caller,
        kernel_name=kernel_name,
        output_dir=output_dir,
    )

    size = 256

    input = torch.randn(size, dtype=torch.float32, device=device)
    scale = 0.125
    output = torch.empty_like(input)

    kernel(input, scale, output)

    expected = input * scale

    assert torch.allclose(output, expected)


@pytest.mark.parametrize("device", get_available_devices())
def test_aot_with_static_non_power_of_two_innermost_sizes(device):
    def _arrangement(input, output):
        return input.tile((3,)), output.tile((3,))

    def _application(input, output):
        output = input  # noqa: F841

    tensors = (
        Tensor(1, dtype=ninetoothed.float32),
        Tensor(1, dtype=ninetoothed.float32),
    )

    kernel_name = (
        f"static_non_power_of_two_innermost_sizes{_generate_kernel_name_suffix()}"
    )
    output_dir = ninetoothed.generation.CACHE_DIR

    kernel = ninetoothed.make(
        _arrangement,
        _application,
        tensors,
        caller=device,
        kernel_name=kernel_name,
        output_dir=output_dir,
    )

    input = torch.randn((3,), dtype=torch.float32, device=device)
    output = torch.empty_like(input)

    kernel(input, output)

    assert torch.allclose(input, output)


def test_overflow_terms():
    terms = ninetoothed.aot._overflow_terms(("input", "scale"), (2, 0))

    assert terms == (
        "input.shape[0] > 2147483647ULL",
        "input.strides[0] > 2147483647LL",
        "input.strides[0] < -2147483648LL",
        "input.shape[1] > 2147483647ULL",
        "input.strides[1] > 2147483647LL",
        "input.strides[1] < -2147483648LL",
    )


def test_enumerate_dim_specs_includes_joint_specs():
    launch_arg_names = ("input", "other", "output")
    per_tensor_dims = ((1, 0), (1, 0), (1, 0))

    specs = ninetoothed.aot._enumerate_dim_specs(launch_arg_names, per_tensor_dims)

    assert (("input", 1), ("other", 1), ("output", 1)) in specs
    assert (("input", 0), ("other", 1), ("output", 1)) in specs
    assert (("input", 0), ("other", 0), ("output", 1)) in specs
    assert () in specs


def test_enumerate_variant_specs_keeps_joint_specs_and_fallback():
    input = Tensor(2, dtype=ninetoothed.float16, name="input")
    output = Tensor(2, dtype=ninetoothed.float16, name="output")
    tensors = (input, output)

    def _find_tensor_by_source_name(tensors, name):
        for tensor in tensors:
            if tensor.source.name == name:
                return tensor

        return None

    variant_specs = ninetoothed.aot._enumerate_variant_specs(
        ("input", "output"), tensors, _find_tensor_by_source_name
    )

    assert any(
        divisibility_spec == ()
        and contiguity_spec == ()
        for _, divisibility_spec, contiguity_spec, _, _ in variant_specs
    )
    assert any(
        divisibility_spec == (("input", 0), ("output", 0))
        and contiguity_spec == (("input", 0), ("output", 0))
        for _, divisibility_spec, contiguity_spec, _, _ in variant_specs
    )
    assert variant_specs[-1][1:] == (
        (),
        (),
        ninetoothed.dtype.int64,
        ninetoothed.dtype.int64,
    )


@pytest.mark.parametrize("device", get_available_devices())
def test_aot_generated_source_contains_specialized_variants(device, tmp_path):
    kernel_name = f"aot_source_variants{_generate_kernel_name_suffix()}"
    output_dir = tmp_path / kernel_name
    launch_arg_names = ("input", "output")
    tensor_ndims = (2, 2)
    base_spec = (("input", 1), ("output", 1))
    alt_spec = (("input", 0), ("output", 0))

    _make_copy_kernel(kernel_name, output_dir, device)

    dispatcher_source = (output_dir / f"{kernel_name}.cpp").read_text()
    base_suffix = ninetoothed.aot._variant_suffix(
        base_spec,
        base_spec,
        launch_arg_names,
        tensor_ndims,
        size_type=ninetoothed.dtype.int32,
        stride_type=ninetoothed.dtype.int32,
    )
    alt_suffix = ninetoothed.aot._variant_suffix(
        alt_spec,
        alt_spec,
        launch_arg_names,
        tensor_ndims,
        size_type=ninetoothed.dtype.int32,
        stride_type=ninetoothed.dtype.int32,
    )
    fallback_suffix = ninetoothed.aot._variant_suffix(
        (),
        (),
        launch_arg_names,
        tensor_ndims,
        size_type=ninetoothed.dtype.int64,
        stride_type=ninetoothed.dtype.int64,
    )

    assert f"launch_{kernel_name}_{base_suffix}" in dispatcher_source
    assert f"launch_{kernel_name}_{alt_suffix}" in dispatcher_source
    assert f"launch_{kernel_name}_{fallback_suffix}" in dispatcher_source
    assert (
        "if (input.shape[1] % 16 == 0 && output.shape[1] % 16 == 0 "
        "&& input.strides[1] == 1 && output.strides[1] == 1)"
    ) in dispatcher_source


@pytest.mark.parametrize("device", get_available_devices())
def test_aot_specialization_and_fallback_correctness(device, tmp_path):
    kernel_name = f"aot_correctness_variants{_generate_kernel_name_suffix()}"
    output_dir = tmp_path / kernel_name
    kernel = _make_copy_kernel(kernel_name, output_dir, device)

    contiguous_input = torch.randn((32, 48), dtype=torch.float32, device=device)
    contiguous_output = torch.empty_like(contiguous_input)
    kernel(contiguous_input, contiguous_output)
    assert torch.allclose(contiguous_output, contiguous_input)

    transposed_input = torch.randn((48, 32), dtype=torch.float32, device=device).t()
    transposed_output = torch.empty((48, 32), dtype=torch.float32, device=device).t()
    kernel(transposed_input, transposed_output)
    assert torch.allclose(transposed_output, transposed_input)

    non_divisible_input = torch.randn((31, 47), dtype=torch.float32, device=device)
    non_divisible_output = torch.empty_like(non_divisible_input)
    kernel(non_divisible_input, non_divisible_output)
    assert torch.allclose(non_divisible_output, non_divisible_input)

    non_contiguous_input = torch.randn((64, 96), dtype=torch.float32, device=device)[
        ::2, ::2
    ]
    non_contiguous_output = torch.empty((64, 96), dtype=torch.float32, device=device)[
        ::2, ::2
    ]
    kernel(non_contiguous_input, non_contiguous_output)
    assert torch.allclose(non_contiguous_output, non_contiguous_input)


def _make_copy_kernel(kernel_name, output_dir, device):
    def _arrangement(input, output):
        return input.tile((16, 16)), output.tile((16, 16))

    def _application(input, output):
        output = input  # noqa: F841

    tensors = (
        Tensor(2, dtype=ninetoothed.float32, name="input"),
        Tensor(2, dtype=ninetoothed.float32, name="output"),
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    return ninetoothed.make(
        _arrangement,
        _application,
        tensors,
        caller=device,
        kernel_name=kernel_name,
        output_dir=output_dir,
    )


def _generate_kernel_name_suffix():
    count = _generate_kernel_name_suffix._kernel_count
    _generate_kernel_name_suffix._kernel_count += 1

    return f"_{count}"


_generate_kernel_name_suffix._kernel_count = 0
