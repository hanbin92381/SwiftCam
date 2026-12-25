# Copied from https://github.com/lllyasviel/FramePack/tree/main/demo_utils
# Apache-2.0 License
# By lllyasviel

import torch


cpu = torch.device("cpu")
gpu = torch.device(f"cuda:{torch.cuda.current_device()}")
gpu_complete_modules = []


class DynamicSwapInstaller:
    @staticmethod
    def _install_module(module: torch.nn.Module, **kwargs):
        original_class = module.__class__
        module.__dict__["forge_backup_original_class"] = original_class

        def hacked_get_attr(self, name: str):
            if "_parameters" in self.__dict__:
                parameters = self.__dict__["_parameters"]
                if name in parameters:
                    parameter = parameters[name]
                    if parameter is None:
                        return None
                    if parameter.__class__ == torch.nn.Parameter:
                        return torch.nn.Parameter(
                            parameter.to(**kwargs),
                            requires_grad=parameter.requires_grad,
                        )
                    return parameter.to(**kwargs)
            if "_buffers" in self.__dict__:
                buffers = self.__dict__["_buffers"]
                if name in buffers:
                    return buffers[name].to(**kwargs)
            return super(original_class, self).__getattr__(name)

        module.__class__ = type(
            "DynamicSwap_" + original_class.__name__,
            (original_class,),
            {"__getattr__": hacked_get_attr},
        )

    @staticmethod
    def _uninstall_module(module: torch.nn.Module):
        if "forge_backup_original_class" in module.__dict__:
            module.__class__ = module.__dict__.pop("forge_backup_original_class")

    @staticmethod
    def install_model(model: torch.nn.Module, **kwargs):
        for module in model.modules():
            DynamicSwapInstaller._install_module(module, **kwargs)

    @staticmethod
    def uninstall_model(model: torch.nn.Module):
        for module in model.modules():
            DynamicSwapInstaller._uninstall_module(module)


def fake_diffusers_current_device(
    model: torch.nn.Module,
    target_device: torch.device,
):
    if hasattr(model, "scale_shift_table"):
        model.scale_shift_table.data = model.scale_shift_table.data.to(target_device)
        return

    for _, module in model.named_modules():
        if hasattr(module, "weight"):
            module.to(target_device)
            return


def get_cuda_free_memory_gb(device=None):
    if device is None:
        device = gpu

    memory_stats = torch.cuda.memory_stats(device)
    bytes_active = memory_stats["active_bytes.all.current"]
    bytes_reserved = memory_stats["reserved_bytes.all.current"]
    bytes_free_cuda, _ = torch.cuda.mem_get_info(device)
    bytes_inactive_reserved = bytes_reserved - bytes_active
    bytes_total_available = bytes_free_cuda + bytes_inactive_reserved
    return bytes_total_available / (1024**3)


def move_model_to_device_with_memory_preservation(
    model,
    target_device,
    preserved_memory_gb=0,
):
    print(
        f"Moving {model.__class__.__name__} to {target_device} "
        f"with preserved memory: {preserved_memory_gb} GB"
    )

    for module in model.modules():
        if get_cuda_free_memory_gb(target_device) <= preserved_memory_gb:
            torch.cuda.empty_cache()
            return

        if hasattr(module, "weight"):
            module.to(device=target_device)

    model.to(device=target_device)
    torch.cuda.empty_cache()


def offload_model_from_device_for_memory_preservation(
    model,
    target_device,
    preserved_memory_gb=0,
):
    print(
        f"Offloading {model.__class__.__name__} from {target_device} "
        f"to preserve memory: {preserved_memory_gb} GB"
    )

    for module in model.modules():
        if get_cuda_free_memory_gb(target_device) >= preserved_memory_gb:
            torch.cuda.empty_cache()
            return

        if hasattr(module, "weight"):
            module.to(device=cpu)

    model.to(device=cpu)
    torch.cuda.empty_cache()


def unload_complete_models(*args):
    for model in gpu_complete_modules + list(args):
        model.to(device=cpu)
        print(f"Unloaded {model.__class__.__name__} as complete.")

    gpu_complete_modules.clear()
    torch.cuda.empty_cache()


def load_model_as_complete(model, target_device, unload=True):
    if unload:
        unload_complete_models()

    model.to(device=target_device)
    print(f"Loaded {model.__class__.__name__} to {target_device} as complete.")

    gpu_complete_modules.append(model)
