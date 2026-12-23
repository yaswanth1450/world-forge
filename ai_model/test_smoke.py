import torch
import torch.nn as nn
from eval_worldforge import run_evaluation
from optimizer import optimize_model


class MockWorldModel(nn.Module):
    """Tiny placeholder simulating a DiT denoiser conditioned on action tokens."""
    def __init__(self, dim: int = 128):
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, frame: torch.Tensor, actions: torch.Tensor, num_steps: int) -> torch.Tensor:
        T = actions.shape[0]
        frames = []
        cur = frame.clone()
        for t in range(T):
            # Simulate diffusion denoising steps
            dummy = torch.randn(1, 128, device=frame.device)
            for _ in range(num_steps):
                dummy = self.proj(dummy)
            act = int(actions[t].item())
            if act == 1:      # TURN_LEFT -> scene shifts right
                cur = torch.roll(cur, shifts=2, dims=-1)
            elif act == 2:    # TURN_RIGHT -> scene shifts left
                cur = torch.roll(cur, shifts=-2, dims=-1)
            frames.append(cur.clamp(0, 1))
        return torch.stack(frames, dim=0)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running smoke test on: {device}")

    for mode in ["baseline", "compiled", "int8"]:
        base = MockWorldModel()
        opt_model = optimize_model(base, mode=mode, device=device)

        # Compare 20-step "teacher" vs 4-step "distilled"
        run_evaluation(
            name=f"mock_{mode}_20step",
            model_fn=opt_model,
            device=device,
            num_frames=30,
            num_steps=20,
            mode=mode,
        )
        run_evaluation(
            name=f"mock_{mode}_4step",
            model_fn=opt_model,
            device=device,
            num_frames=30,
            num_steps=4,
            mode=mode,
        )