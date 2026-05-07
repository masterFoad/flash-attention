from flash_attn.cute import fa_logging
from flash_attn.cute.cache_utils import CompileKeyParts, make_compile_key


def test_compile_key_parts_are_sectioned_and_hashable():
    key = make_compile_key(
        semantic=("dtype", 128, False),
        schedule=(128, 64, True),
        instrumentation=(0,),
    )

    assert key == (
        ("semantic", ("dtype", 128, False)),
        ("schedule", (128, 64, True)),
        ("instrumentation", (0,)),
    )
    assert hash(key) == hash(CompileKeyParts(("dtype", 128, False), (128, 64, True), (0,)).as_tuple())


def test_host_only_logging_does_not_change_kernel_compile_key():
    original_level = fa_logging.get_fa_log_level()
    try:
        fa_logging.set_fa_log_level(0)
        off_key = make_compile_key(semantic=("fwd",), schedule=("sm100",), instrumentation=(fa_logging.get_kernel_log_level(),))

        fa_logging.set_fa_log_level(1)
        host_key = make_compile_key(semantic=("fwd",), schedule=("sm100",), instrumentation=(fa_logging.get_kernel_log_level(),))

        fa_logging.set_fa_log_level(2)
        kernel_key = make_compile_key(semantic=("fwd",), schedule=("sm100",), instrumentation=(fa_logging.get_kernel_log_level(),))

        assert off_key == host_key
        assert kernel_key != off_key
    finally:
        fa_logging.set_fa_log_level(original_level)


def test_device_printf_does_not_use_host_only_level():
    cute_dir = __import__("pathlib").Path(__file__).resolve().parents[2] / "flash_attn" / "cute"
    offenders = []
    for path in cute_dir.rglob("*.py"):
        if path.name == "fa_logging.py":
            continue
        for lineno, line in enumerate(path.read_text().splitlines(), 1):
            if "fa_printf(1" in line:
                offenders.append(f"{path.relative_to(cute_dir)}:{lineno}:{line.strip()}")
    assert offenders == []
