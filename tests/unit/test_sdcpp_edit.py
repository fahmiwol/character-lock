"""Editor adapter builds a valid sd-cli command without running a GPU."""
import importlib.util
import os
import types

HERE = os.path.dirname(__file__)
spec = importlib.util.spec_from_file_location("sdcpp_edit", os.path.join(HERE, "..", "..", "scripts", "editors", "sdcpp_edit.py"))
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)


def test_command_has_model_set_refs_size_and_offload(tmp_path):
    pf = tmp_path / "p.txt"; pf.write_text("draw a thin kite motif", encoding="utf-8")
    a = types.SimpleNamespace(sd="sd-cli.exe", crop="crop.png", ref=["motif.jpg"], prompt_file=str(pf), out="o.png",
                              seed=7, steps=4, cfg=1.0)
    files = {"diffusion": "d.gguf", "llm": "q.gguf", "vae": "v.safetensors"}
    cmd = mod.build_cmd(a, files, (672, 1024))
    j = " ".join(cmd)
    assert cmd[0] == "sd-cli.exe" and "--diffusion-model d.gguf" in j and "--llm q.gguf" in j and "--vae v.safetensors" in j
    assert cmd.count("-r") == 2 and cmd[cmd.index("-r") + 1] == "crop.png"           # the crop is the first reference
    assert "-W 672 -H 1024" in j and "--seed 7" in j and "--offload-to-cpu" in j and "--cfg-scale 1.0" in j
