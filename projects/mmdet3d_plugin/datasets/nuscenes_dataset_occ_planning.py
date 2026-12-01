"""NuScenesDatasetOccPlanning — Occ3D 데이터셋에 ego planning GT 를 추가.

`NuScenesDatasetOccpancy` 의 서브클래스. `get_data_info` 가 호출될 때 같은 scene 안에서
앞·뒤 키프레임을 chain 으로 따라가 다음 정보를 input_dict 에 더한다:

  future_waypoints : (T, 3) float32 — 현재 ego frame 기준 (Δx, Δy, Δz)
                                       (z 는 평지에선 ≈0 이지만 3D occupancy 와의 일관성·
                                        향후 3D collision check 를 위해 명시 보관)
  future_valid     : (T,)  bool     — 해당 스텝이 valid 한지 (scene 종료 등으로 부족하면 False)
  ego_state        : (4,)  float32  — [vx, vy, vyaw, speed] — 직전 프레임 차분 기반

후속 파이프라인은 그대로. 새 키 3개를 Collect3D 의 `keys=[...]` 에 추가하면 학습 텐서로 흘러간다.

`evaluate` 는 부모(NuScenesDatasetOccpancy) 의 occ mIoU 에 더해 (occ_pred, traj_pred) 튜플이
들어오면 planning L2 @ 1/2/3s 와 (옵션) 3D collision rate 를 함께 계산해 반환한다.
"""
import numpy as np
from pyquaternion import Quaternion

from mmdet3d.datasets import DATASETS
from .nuscenes_dataset_occ import NuScenesDatasetOccpancy


def _T_from(translation, rotation_quat_wxyz):
    """ego→global 4×4 매트릭스를 만든다. rotation: nuScenes 의 [w,x,y,z] 쿼터니언."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Quaternion(rotation_quat_wxyz).rotation_matrix
    T[:3, 3] = np.asarray(translation, dtype=np.float64)
    return T


@DATASETS.register_module()
class NuScenesDatasetOccPlanning(NuScenesDatasetOccpancy):
    """Adds future ego waypoints + ego state to each sample for E2E planning."""

    def __init__(self, *args, num_future_steps=12, dt=0.5, max_step_gap=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.num_future_steps = int(num_future_steps)
        self.dt = float(dt)
        # 두 키프레임 사이 시간 간격 (초) 이 이 값 초과면 scene chain 끊긴 걸로 본다.
        self.max_step_gap = float(max_step_gap)

    # ---- helpers ----------------------------------------------------------
    def _same_scene(self, i, j):
        return (0 <= i < len(self.data_infos) and 0 <= j < len(self.data_infos)
                and self.data_infos[i]['scene_token'] == self.data_infos[j]['scene_token'])

    def _t_seconds(self, i):
        return self.data_infos[i]['timestamp'] / 1e6

    def _ego2global(self, i):
        inf = self.data_infos[i]
        return _T_from(inf['ego2global_translation'], inf['ego2global_rotation'])

    # ---- planning targets -------------------------------------------------
    def _future_waypoints(self, idx):
        """idx 의 ego frame 기준 미래 3D (Δx, Δy, Δz) waypoints. 부족하면 0 + valid=False."""
        T = self.num_future_steps
        wpts = np.zeros((T, 3), dtype=np.float32)
        valid = np.zeros((T,), dtype=bool)
        cur_e2g = self._ego2global(idx)
        cur_g2e = np.linalg.inv(cur_e2g)
        prev_t = self._t_seconds(idx)
        j = idx
        for k in range(T):
            j += 1
            if not self._same_scene(idx, j):
                break
            tj = self._t_seconds(j)
            if tj - prev_t > self.max_step_gap:
                break
            prev_t = tj
            fut_e2g = self._ego2global(j)
            rel = cur_g2e @ fut_e2g                 # future ego pose in current ego frame
            wpts[k] = rel[:3, 3].astype(np.float32)  # (Δx, Δy, Δz)
            valid[k] = True
        return wpts, valid

    def _ego_state(self, idx):
        """[vx, vy, vyaw, speed] — 직전 프레임 (idx-1) 차분으로 추정. scene 시작이면 0."""
        if not self._same_scene(idx, idx - 1):
            return np.zeros((4,), dtype=np.float32)
        cur_e2g = self._ego2global(idx)
        prv_e2g = self._ego2global(idx - 1)
        dt = max(self._t_seconds(idx) - self._t_seconds(idx - 1), 1e-3)
        # 직전 ego origin 을 현재 ego frame 으로 가져옴 → 음수 변위가 곧 우리 진행 방향
        rel = np.linalg.inv(cur_e2g) @ prv_e2g
        dx, dy = -rel[0, 3], -rel[1, 3]              # 현재 frame 기준 우리가 움직인 거리
        vx, vy = dx / dt, dy / dt
        # yaw 변화: rotation matrix 의 z-축 회전 차이 → arctan2
        R_diff = cur_e2g[:3, :3] @ prv_e2g[:3, :3].T
        vyaw = float(np.arctan2(R_diff[1, 0], R_diff[0, 0])) / dt
        speed = float(np.hypot(vx, vy))
        return np.array([vx, vy, vyaw, speed], dtype=np.float32)

    # ---- override ---------------------------------------------------------
    def get_data_info(self, index):
        input_dict = super().get_data_info(index)
        wpts, valid = self._future_waypoints(index)
        input_dict['future_waypoints'] = wpts
        input_dict['future_valid'] = valid
        input_dict['ego_state'] = self._ego_state(index)
        return input_dict

    # ---- evaluation: occ mIoU + planning L2/collision ---------------------
    def evaluate(self, results, runner=None, show_dir=None, **eval_kwargs):
        """results 가 [{'occ': …, 'traj': …}] dict list 면 planning metric 도 함께 출력.
        하위 호환: tuple 이거나 numpy 인 경우도 처리.  그렇지 않으면 부모 평가만."""
        if len(results) == 0:
            return super().evaluate(results, runner=runner, show_dir=show_dir, **eval_kwargs)
        r0 = results[0]
        if isinstance(r0, dict) and 'occ' in r0:                    # 새 포맷
            occ_only = [r['occ'] for r in results]
            traj_only = [np.asarray(r['traj'], dtype=np.float32) for r in results]
        elif isinstance(r0, tuple) and len(r0) == 2:                # 구 포맷 호환
            occ_only = [r[0] for r in results]
            traj_only = [np.asarray(r[1], dtype=np.float32) for r in results]
        else:
            occ_only, traj_only = results, None

        # 1) occ mIoU (부모 호출)
        eval_results = super().evaluate(occ_only, runner=runner, show_dir=show_dir, **eval_kwargs)

        # 2) planning metrics
        if traj_only is not None:
            plan = self._evaluate_planning(traj_only, occ_only)
            print('\n===> planning metrics:')
            for k, v in plan.items():
                print(f'  {k}: {v:.4f}')
            if isinstance(eval_results, dict):
                eval_results.update(plan)
            else:                                         # 부모가 dict 아닌 걸 반환했으면 새 dict
                eval_results = {'occ': eval_results, **plan}
        return eval_results

    def _evaluate_planning(self, traj_preds, occ_preds=None):
        """
        traj_preds : len-N list of (T, 3) np.ndarray (현재 ego frame 기준 Δxyz)
        occ_preds  : (옵션) len-N list of (Dx, Dy, Dz) np.ndarray — 3D collision check 용
        반환: dict — planning_L2_{1.0s,2.0s,3.0s}, planning_L2_mean,
                     (optional) planning_collision_{1.0s,2.0s,3.0s}
        """
        T = self.num_future_steps
        sum_l2 = np.zeros(T, dtype=np.float64)
        count = np.zeros(T, dtype=np.float64)
        coll_sum = np.zeros(T, dtype=np.float64)
        coll_count = np.zeros(T, dtype=np.float64)

        # 차량 box (m) — collision check 용. nuScenes 평균 sedan: L 4.5 × W 1.85 × H 1.5
        veh_half = np.array([4.5 / 2, 1.85 / 2, 1.5 / 2], dtype=np.float32)
        voxel = np.array([0.4, 0.4, 0.4], dtype=np.float32)
        pc_min = np.array([-40.0, -40.0, -1.0], dtype=np.float32)
        # 충돌로 보지 않는 Occ3D-nuScenes 클래스: free(17) + 지면/평면류
        # (11 driveable_surface, 12 other_flat, 13 sidewalk, 14 terrain).
        # 도로 위 주행은 정상이므로 지면을 빼지 않으면 collision 이 무조건 1.0 이 된다.
        # 나머지(객체 0~10, manmade 15, vegetation 16)와 겹치면 충돌.
        non_collision_labels = np.array([11, 12, 13, 14, 17], dtype=np.int64)

        for idx, traj_pred in enumerate(traj_preds):
            wpts_gt, valid = self._future_waypoints(idx)            # (T, 3), (T,)
            if traj_pred.shape != wpts_gt.shape:
                # 안전장치: T 차이 보정 (예측 T 가 더 짧으면 short eval 만)
                t_eff = min(traj_pred.shape[0], wpts_gt.shape[0])
                tp = traj_pred[:t_eff]; tg = wpts_gt[:t_eff]; v = valid[:t_eff]
            else:
                tp, tg, v = traj_pred, wpts_gt, valid
            l2 = np.linalg.norm(tp - tg, axis=-1).astype(np.float64)
            sum_l2[:len(l2)] += l2 * v
            count[:len(v)] += v.astype(np.float64)

            # ---- (옵션) 3D collision : 예측 waypoint 위치 ± veh_half 가 predicted occ 의 obstacle voxel 과 겹치는지 ----
            if occ_preds is not None:
                occ = np.asarray(occ_preds[idx])
                for t in range(len(tp)):
                    if not v[t]:
                        continue
                    cx, cy, cz = tp[t]
                    lo = np.floor((np.array([cx, cy, cz]) - veh_half - pc_min) / voxel).astype(int)
                    hi = np.ceil((np.array([cx, cy, cz]) + veh_half - pc_min) / voxel).astype(int)
                    lo = np.clip(lo, 0, np.array(occ.shape) - 1)
                    hi = np.clip(hi, 0, np.array(occ.shape) - 1)
                    sub = occ[lo[0]:hi[0]+1, lo[1]:hi[1]+1, lo[2]:hi[2]+1]
                    # obstacle = non_collision_labels(지면+free) 가 아닌 voxel
                    coll = int((~np.isin(sub, non_collision_labels)).any())
                    coll_sum[t] += coll
                    coll_count[t] += 1

        mean_l2 = sum_l2 / np.maximum(count, 1.0)
        out = {}
        # 1s / 2s / 3s 는 step index (Δt=0.5 일 때) = 2 / 4 / 6
        for step in (2, 4, 6):
            if step - 1 < T:
                sec = step * self.dt
                out[f'planning_L2_{sec:.1f}s'] = float(mean_l2[step - 1])
        out['planning_L2_mean_3s'] = float(mean_l2[:6].mean()) if T >= 6 else float(mean_l2.mean())

        if occ_preds is not None and coll_count.sum() > 0:
            coll_rate = coll_sum / np.maximum(coll_count, 1.0)
            for step in (2, 4, 6):
                if step - 1 < T:
                    sec = step * self.dt
                    out[f'planning_collision_{sec:.1f}s'] = float(coll_rate[step - 1])
        return out
