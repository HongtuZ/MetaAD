"""Exercise full-step capture with two update schedules and nonconstant inputs."""

import copy

import pytest
import torch

from scripts.common.rl_cuda_graph import GraphSteps, prepare_optimizers


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_graph_updates_and_optimizer_state():
    torch.manual_seed(31)
    with torch.cuda.stream(torch.cuda.Stream()):
        actor = torch.nn.Linear(7, 2, device="cuda")
        critic = torch.nn.Linear(7, 2, device="cuda")

        def learner(a, c):
            oa = torch.optim.AdamW(a.parameters(), lr=0.001)
            oc = torch.optim.Adam(c.parameters(), lr=0.01)
            prepare_optimizers(oa, oc)

            def step(b, update, sync):
                oc.zero_grad(set_to_none=True)
                q = c(b["x"]).float().square().mean()
                q.backward()
                oc.step()
                result = {"q": q.detach()}
                if update:
                    oa.zero_grad(set_to_none=True)
                    loss = (a(b["x"]) - c(b["x"]).detach()).square().mean()
                    loss.backward()
                    oa.step()
                    result["loss"] = loss.detach()
                return result

            return step, oa, oc

        reference, _, _ = learner(copy.deepcopy(actor), copy.deepcopy(critic))
        step, oa, oc = learner(actor, critic)
        runner = GraphSteps(step, 1)
        for i in range(50):
            x = {"x": torch.randn(32, 7, device="cuda")}
            update = i % 2 == 1
            ref = reference(x, update, update)
            result = runner(x, update)
            for k, v in ref.items():
                torch.testing.assert_close(result[k], v, atol=1e-6, rtol=1e-5)
        assert runner.replays == 26
        assert oa.state[actor.weight]["step"].item() == 25
        assert oc.state[critic.weight]["step"].item() == 50
