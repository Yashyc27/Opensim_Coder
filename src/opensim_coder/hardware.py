from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class HardwareInfo:
    device: str
    device_name: str
    cuda_available: bool
    cuda_version: str | None
    total_memory_gb: float | None
    qlora_available: bool


def inspect_hardware() -> HardwareInfo:
    try:
        import torch
    except (ImportError, OSError):
        return HardwareInfo(
            device="cpu",
            device_name="CPU",
            cuda_available=False,
            cuda_version=None,
            total_memory_gb=None,
            qlora_available=False,
        )

    if not torch.cuda.is_available():
        return HardwareInfo(
            device="cpu",
            device_name="CPU",
            cuda_available=False,
            cuda_version=None,
            total_memory_gb=None,
            qlora_available=False,
        )

    properties = torch.cuda.get_device_properties(0)
    try:
        import bitsandbytes  # noqa: F401

        bnb_available = True
    except Exception:
        bnb_available = False
    return HardwareInfo(
        device="cuda:0",
        device_name=properties.name,
        cuda_available=True,
        cuda_version=torch.version.cuda,
        total_memory_gb=round(properties.total_memory / (1024**3), 1),
        qlora_available=bnb_available,
    )


def hardware_dict() -> dict[str, object]:
    return asdict(inspect_hardware())
