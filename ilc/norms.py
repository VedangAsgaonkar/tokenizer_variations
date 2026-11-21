import torch

from module_rms_logging import ModuleRMSLogger


class LayerNormLogger(ModuleRMSLogger):
    def __call__(self, ctx):
        self.capture = (ctx.step + 1) % self.every == 0
        if ctx.step % self.every:
            return {}

        for name, module in ctx.model.named_modules():
            params = list(module.parameters(recurse=False))
            prefix = f"rms/{name or 'root'}"
            self.record(f"{prefix}/parameter", params)
            self.record(f"{prefix}/gradient", [p.grad for p in params])

        params = list(ctx.model.parameters())
        self.record("rms/global/parameter", params)
        self.record("rms/global/gradient", [p.grad for p in params])
        stats = {}
        for key, samples in self.samples.items():
            square = torch.stack([s for s, _ in samples]).sum()
            count = sum(n for _, n in samples)
            stats[key] = (square / count).sqrt()
            stats["norm/" + key.removeprefix("rms/")] = square.sqrt()
            stats["numel/" + key.removeprefix("rms/")] = count
        self.samples.clear()
        return stats
