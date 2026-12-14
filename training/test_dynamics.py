"""Physical integration, shared calibration, and learned residual acceptance checks."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import xacro
import xml.etree.ElementTree as ET

from remy_model import load_vehicle, xacro_mappings
from remy_sim.gym_env import RemyRacingEnv
from remy_sim.residual import ResidualModel, scales
from remy_sim.dynamics_training import example_dataset, load_dataset, train

ROOT = Path(__file__).resolve().parents[1]


class SharedProfileTests(unittest.TestCase):
    def test_geometry_and_editable_mass_com_mounts_reach_both_models(self):
        self.assertEqual(load_vehicle()["wheel_radius"], .0325)
        self.assertEqual(load_vehicle()["wheel_separation"], .195)
        with TemporaryDirectory() as directory:
            path = Path(directory)/"vehicle.yaml"
            path.write_text("body_mass: 1.9\ncom_x: -0.05\ncom_y: 0.004\ncom_z: 0.08\nlidar_xyz: [0.12, 0.01, 0.17]\n")
            vehicle = load_vehicle(path)
            mappings = xacro_mappings(vehicle)
            mappings.update(gazebo="false", use_ros2_control="false", mesh_dir="unused", controllers_file="unused")
            for package, filename, lidar in (("remy_sim", "remy_sim.urdf.xacro", "lidar_link_joint"),):
                robot = ET.fromstring(xacro.process_file(str(ROOT/f"ros2_ws/src/{package}/urdf/{filename}"), mappings=mappings).toxml())
                body = robot.find("link[@name='base_link']/inertial")
                self.assertEqual(float(body.find("mass").get("value")), 1.9)
                self.assertEqual([float(x) for x in body.find("origin").get("xyz").split()], [-.05, .004, .08])
                mount = robot.find(f"joint[@name='{lidar}']/origin")
                self.assertEqual([float(x) for x in mount.get("xyz").split()], [.12, .01, .17])


class ResidualTests(unittest.TestCase):
    def test_training_bounds_and_checkpoint_round_trip(self):
        rng = np.random.default_rng(4)
        model = ResidualModel(scales(load_vehicle()), hidden=12)
        features = rng.normal(size=(180, 17))*model.input_scale
        target = np.tanh(features[:, :8]/model.input_scale[:8]*.2)*model.limits
        before = np.mean(np.square(target/model.limits))
        loss = model.fit(features, target, epochs=400)
        self.assertLess(loss, before*.08)
        self.assertTrue(np.all(np.abs(model.predict(features*100)) <= model.limits))
        with TemporaryDirectory() as directory:
            path = Path(directory)/"model.json"
            model.save(path)
            np.testing.assert_array_equal(ResidualModel.load(path).predict(features), model.predict(features))
            data = json.loads(path.read_text()); data["dt"] = .05; path.write_text(json.dumps(data))
            with self.assertRaises(ValueError): ResidualModel.load(path)

    def test_zero_model_preserves_physics_and_nonzero_model_changes_it(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)/"model.json"
            model = ResidualModel(scales(load_vehicle()))
            model.save(path)
            with RemyRacingEnv(gate_count=1) as nominal, RemyRacingEnv(gate_count=1, residual_model=path) as corrected:
                np.testing.assert_array_equal(nominal.reset(seed=5)[0], corrected.reset(seed=5)[0])
                for action in ([.3,.4], [.2,.5], [-.1,.3]):
                    a, b = nominal.step(action), corrected.step(action)
                    np.testing.assert_array_equal(a[0], b[0])
                    self.assertEqual(a[1:4], b[1:4])
                corrected.residual.b2[:] = [.5, -.5, .3, .2, 0., .05, .05, .2]
                a, b = nominal.step([.4,.4]), corrected.step([.4,.4])
                self.assertGreater(np.max(np.abs(a[0]-b[0])), 1e-5)
                self.assertLessEqual(np.max(np.abs(b[4]["motor_torque_nm"])), .18)
                corrected.reset(seed=5)
                np.testing.assert_array_equal(corrected._previous_reference, [0,0])

    def test_state_restore_round_trip_with_nonzero_com_and_twist(self):
        with RemyRacingEnv(dynamics_only=True) as env:
            env.reset(seed=2)
            for _ in range(10): env.advance_dynamics([4,6])
            state = env.dynamics_state()
            env.set_dynamics_state(state)
            np.testing.assert_allclose(env.dynamics_state(), state, rtol=0, atol=2e-7)

    def test_identification_improves_unseen_motion(self):
        with TemporaryDirectory() as directory:
            train_path, validation_path, checkpoint = [Path(directory)/x for x in ("train.npz", "validation.npz", "model.json")]
            example_dataset(train_path, steps=180, seed=41)
            example_dataset(validation_path, steps=130, seed=57)
            result = train(train_path, validation_path, checkpoint, epochs=1200)
            self.assertLess(result["residual"]["one_step_normalized_rmse"], result["baseline"]["one_step_normalized_rmse"]*.8)
            self.assertLess(result["residual"]["rollout_normalized_rmse"], result["baseline"]["rollout_normalized_rmse"])
            model = ResidualModel.load(checkpoint)
            altered = load_vehicle(); altered["com_z"] += .01
            with self.assertRaises(ValueError): model.check_vehicle(altered)
            with self.assertRaises(ValueError): train(train_path, train_path, checkpoint)
            bad = Path(directory)/"bad.npz"
            data = load_dataset(train_path)
            indices = [0,1,2,90,91,92]
            segments = Path(directory)/"segments.npz"
            np.savez(segments, states=data["states"][indices], next_states=data["next_states"][indices],
                     actions=data["actions"][indices], episode_starts=[True,False,False,True,False,False], dt=.02)
            self.assertEqual(load_dataset(segments)["starts"].tolist(), [True,False,False,True,False,False])
            np.savez(segments, states=data["states"][indices], next_states=data["next_states"][indices],
                     actions=data["actions"][indices], dt=.02)
            with self.assertRaises(ValueError): load_dataset(segments)
            np.savez(bad, states=data["states"], actions=data["actions"], dt=.1)
            with self.assertRaises(ValueError): load_dataset(bad)


if __name__ == "__main__":
    unittest.main()
