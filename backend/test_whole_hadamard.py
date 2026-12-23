"""CPU checks through the job-screen translator; no model load."""
import unittest

from aitk_bridge import inspect_job


def inspect(network, **training):
    return inspect_job({"config":{"name":"packed-hadamard-cpu-fixture","process":[{
        "training_folder":"fixture-output",
        "model":{"arch":"moss_image:base","name_or_path":"base.safetensors","quantize":False},
        "network":network,
        "datasets":[{"folder_path":"images","resolution":[256],"caption_ext":"txt"}],
        "train":{"optimizer":"adafactor","steps":4,"dtype":"bf16","loss_type":"mse",
                 "batch_size":1,"gradient_accumulation":1,"timestep_type":"linear",
                 "noise_scheduler":"flowmatch","content_or_style":"content",
                 "cache_text_embeddings":True,"disable_sampling":True,"lr":2.67e-6,
                 "optimizer_params":{},"train_unet":True,"train_text_encoder":False,**training},
        "save":{"save_format":"comfy"}
    }]}})


class Tests(unittest.TestCase):
    def test_whole_job_opt_in_preserves_native_base_recipe(self):
        ordinary = inspect({"type":"full"})
        packed = inspect({"type":"full","whole_hadamard_int8":True})
        self.assertTrue(ordinary["ready"],ordinary["errors"])
        self.assertTrue(packed["ready"],packed["errors"])
        self.assertEqual(ordinary["draft"],packed["draft"])
        self.assertNotIn("whole_hadamard_int8",ordinary["compat"])
        self.assertTrue(packed["compat"]["whole_hadamard_int8"])
        self.assertTrue(packed["compat"]["strict_resume_recipe"])

    def test_invalid_jobs_fail(self):
        for network,train in (
            ({"type":"full","whole_hadamard_int8":"yes"},{}),
            ({"type":"lora","whole_hadamard_int8":True},{"optimizer":"adamw"}),
            ({"type":"full","whole_hadamard_int8":True},{"optimizer_params":{"weight_decay":0.01}}),
            ({"type":"full","whole_hadamard_int8":True},
             {"lr_scheduler":"constant_with_warmup","lr_scheduler_params":{"num_warmup_steps":2}}),
        ):
            with self.subTest(network=network,train=train):
                result=inspect(network,**train)
                self.assertFalse(result["ready"],result)
                self.assertTrue(any("Whole Transformer Hadamard" in x for x in result["errors"]),result["errors"])
                self.assertNotIn("whole_hadamard_int8",result["compat"])


if __name__ == "__main__":
    unittest.main()
