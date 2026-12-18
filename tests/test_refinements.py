import importlib
import unittest

import torch

from model_config import check_model_rules


class RefinementTests(unittest.TestCase):
    modules = (
        "model_refined",
        "model_refined_rope",
        "model_refined_lowdropout",
    )

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_parameter_limit_and_output_shape(self):
        for name in self.modules:
            with self.subTest(module=name):
                module = importlib.import_module(name)
                config = module.GPTConfig()
                model = module.GPT(config).eval()
                _, count = check_model_rules(model, config, name)
                self.assertLessEqual(count, 5_000_000)
                self.assertEqual(model(torch.zeros((2, 8), dtype=torch.long)).shape, (2, 8, 512))

    def test_causal_mask(self):
        for name in self.modules:
            with self.subTest(module=name):
                module = importlib.import_module(name)
                model = module.GPT(module.GPTConfig()).eval()
                x = torch.randint(0, 512, (2, 8))
                y = x.clone()
                y[:, 4:] = (y[:, 4:] + 1) % 512
                with torch.no_grad():
                    torch.testing.assert_close(model(x)[:, :4], model(y)[:, :4], atol=1e-6, rtol=1e-5)

    def test_generation(self):
        for name in self.modules:
            with self.subTest(module=name):
                module = importlib.import_module(name)
                model = module.GPT(module.GPTConfig()).eval()
                x = torch.zeros((2, 8), dtype=torch.long)
                output = model.generate(x, 3)
                self.assertEqual(output.shape, (2, 11))
                torch.testing.assert_close(output[:, :8], x)


if __name__ == "__main__":
    unittest.main()
