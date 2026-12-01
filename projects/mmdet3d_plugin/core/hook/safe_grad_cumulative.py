"""누적 그래디언트 + 재개 시 손실 오염을 막는 안전 훅.

⚠️ mmcv 1.5.3 `GradientCumulativeOptimizerHook` 버그:
   `_init()` 이 `residual_iters = max_iters - runner.iter` 로 `divisible_iters` 를 잡는데,
   `after_train_iter` 는 **절대 iter** 와 비교한다(`runner.iter < self.divisible_iters`).
   → 학습 중반 이후 재개(runner.iter > max_iters/2)하면 즉시 else 분기로 가서
     `loss_factor = remainder_iters` 가 되고, residual 이 cumulative_iters 의 배수면 **0** →
     `loss / 0 = Inf` 로 학습이 조용히 오염된다. (mmcv #2083, PR #2093 은 1.5.3 이후 머지)
   우리 운영은 watchdog 자동 재시작이 기본이라 이 경로를 반드시 밟는다.

수정: 분모를 '남은 iteration' 기준으로 매번 올바르게 계산한다.
   · 마지막 불완전 블록에서만 remainder 로 나누고, 그 값이 0 이면 cumulative_iters 로 대체.
"""
from mmcv.runner.hooks import HOOKS
from mmcv.runner.hooks.optimizer import GradientCumulativeOptimizerHook


@HOOKS.register_module()
class SafeGradientCumulativeOptimizerHook(GradientCumulativeOptimizerHook):

    def after_train_iter(self, runner):
        if not self.initialized:
            self._init(runner)
        remaining = runner.max_iters - runner.iter          # 이번 iter 포함 남은 수
        loss_factor = min(self.cumulative_iters, max(remaining, 1))
        loss = runner.outputs['loss'] / loss_factor
        loss.backward()

        if (self.every_n_iters(runner, self.cumulative_iters)
                or self.is_last_iter(runner)):
            if self.grad_clip is not None:
                grad_norm = self.clip_grads(runner.model.parameters())
                if grad_norm is not None:
                    runner.log_buffer.update({'grad_norm': float(grad_norm)},
                                             runner.outputs['num_samples'])
            runner.optimizer.step()
            runner.optimizer.zero_grad()
