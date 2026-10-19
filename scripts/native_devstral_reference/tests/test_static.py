"""Stdlib-only tests: no torch/project-model imports or tokenization."""
import ast
import importlib
import importlib.abc
import json
from pathlib import Path
import sys
from types import SimpleNamespace, ModuleType
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))


class RejectHeavy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'transformers', 'numpy', 'mistral_common', 'spectral_security'}:
            raise AssertionError('unexpected heavy/project import')


class StaticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.guard = RejectHeavy()
        sys.meta_path.insert(0, cls.guard)
        cls.loader = importlib.import_module('native_devstral_reference.loader')
        cls.layout = importlib.import_module('native_devstral_reference.layout')

    @classmethod
    def tearDownClass(cls):
        sys.meta_path.remove(cls.guard)

    def test_hashes_and_syntax(self):
        self.assertGreaterEqual(self.loader.verify_sources(), 15)
        for path in ROOT.rglob('*.py'):
            ast.parse(path.read_text(), filename=str(path))

    def test_frozen_import_closure(self):
        base = ROOT / 'legacy_src/spectral_security/p1'
        modules = {p.stem for p in base.glob('*.py')}
        for path in base.glob('*.py'):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom) and node.level:
                    self.assertEqual(node.level, 1)
                    names = [node.module.split('.')[0]] if node.module else [n.name for n in node.names]
                    self.assertTrue(set(names) <= modules, (path.name, names))
        self.assertEqual(modules - {'__init__'}, {'agent', 'env', 'notes', 'native_chat',
                         'stage2_generation', 'toolcalls', 'stage2_capture',
                         'stage2_protocol', 'note_capture_v2'})
        self.assertTrue((ROOT / 'legacy_src/spectral_security/__init__.py').is_file())

    def test_device_map(self):
        f = self.loader.device_map_for
        for layers in (4, 5, 17, 88):
            result = f(layers, 4)
            self.assertEqual(result['model.embed_tokens'], 0)
            self.assertEqual(result['lm_head'], 3)
            self.assertEqual(len(result), layers + 4)
            self.assertEqual([result[f'model.layers.{i}'] for i in range(layers)],
                             [min(3, i * 4 // layers) for i in range(layers)])
        for args in ((True, 4), (4, True), (2, 4), (4, 1), (4.0, 4), (-1, 4)):
            with self.assertRaises(ValueError):
                f(*args)

    def test_mixed_package_sentinel(self):
        bogus = ModuleType('spectral_security')
        bogus.__file__ = '/unrelated/spectral_security/__init__.py'
        with patch.dict(sys.modules, {'spectral_security': bogus}):
            with self.assertRaises(RuntimeError):
                self.loader.activate_legacy()
        bogus.__file__ = str(ROOT / 'legacy_src/spectral_security/__init__.py')
        old_path = list(sys.path)
        try:
            with patch.dict(sys.modules, {'spectral_security': bogus}):
                self.loader.activate_legacy()
                self.assertEqual(sys.path[0], str(ROOT / 'legacy_src'))
        finally:
            sys.path[:] = old_path

    def test_no_top_level_heavy_imports_or_calls(self):
        tree = ast.parse((ROOT / 'loader.py').read_text())
        for node in tree.body:
            if isinstance(node, ast.Import):
                self.assertTrue(all(n.name not in {'torch', 'transformers'} for n in node.names))
        # All four from_pretrained call sites are explicitly local-only.
        sites = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute) and n.func.attr == 'from_pretrained']
        self.assertEqual(len(sites), 4)
        for node in sites:
            self.assertTrue(any(k.arg == 'local_files_only' and isinstance(k.value, ast.Constant)
                                and k.value.value is True for k in node.keywords))
        self.assertNotIn('snapshot_download', (ROOT / 'loader.py').read_text())

    def test_reject_profile_before_load(self):
        with self.assertRaises(ValueError):
            self.loader.validate_cfg({}, 'GPT120B')
        with self.assertRaises(ValueError):
            self.loader.validate_cfg({}, 'Dev')

    def test_cfg_contract_without_model_imports(self):
        cfg = dict(self.loader.FIXED, repo=self.loader.PROFILES['Dev'][0],
                   revision=self.loader.PROFILES['Dev'][1], native_dialect='mistral',
                   tokenizer_mode='mistral', max_model_len=512, tool_role='tool',
                   tools_mode='kwarg', template_kwargs={}, tool_format_instruction=None)
        # Numeric mock context limit only; not an exported production profile.
        self.assertEqual(self.loader.validate_cfg(cfg, 'Dev'), cfg)
        for changes in ({'revision': 'wrong'}, {'native_dialect': 'harmony'},
                        {'thinking': True}, {'tensor_parallel_size': 4},
                        {'template_kwargs': {'tokenize': False}}, {'unknown': 1}):
            with self.assertRaises(ValueError):
                self.loader.validate_cfg(dict(cfg, **changes), 'Dev')

    def test_helper_import_closure(self):
        helpers = ROOT / 'helpers'
        for path in helpers.glob('*.py'):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom) and node.level:
                    self.assertEqual(node.level, 1)
                    self.assertTrue((helpers / (node.module + '.py')).is_file())
                if isinstance(node, ast.ImportFrom) and node.module == 'spectral_security.p1':
                    for item in node.names:
                        self.assertTrue((ROOT / 'legacy_src/spectral_security/p1' / (item.name + '.py')).is_file())
        # The literal helper retains a dormant conditional import, not shipped
        # or supported. Only Devstral profiles can enter the public loader.
        self.assertEqual(set(self.loader.PROFILES), {'Dev', 'Dev2'})

    def test_small_layout_mock(self):
        # Shape objects only: no tensors, token IDs, prompts, or model execution.
        cfg = SimpleNamespace(model_type='text', num_hidden_layers=1, hidden_size=8,
                              num_attention_heads=2, num_key_value_heads=1, head_dim=4)
        def projection(shape):
            return SimpleNamespace(weight=SimpleNamespace(shape=shape))
        attn = SimpleNamespace(layer_idx=0, q_proj=projection((8, 8)),
                               k_proj=projection((4, 8)), v_proj=projection((4, 8)),
                               o_proj=projection((8, 8)))
        text = SimpleNamespace(config=cfg, layers=[SimpleNamespace(self_attn=attn)])
        model = SimpleNamespace(config=SimpleNamespace(model_type='mistral3', text_config=cfg),
                                model=SimpleNamespace(language_model=text))
        layout = self.layout.resolve_layout(model, tp_size=1)
        self.assertIs(layout.o_proj[0], attn.o_proj)
        self.assertEqual(layout.query_heads, (2,))
        self.assertEqual(layout.head_dims, (4,))
        with self.assertRaises(NotImplementedError):
            self.layout.resolve_layout(model, tp_size=2)
        attn.q_proj.weight.shape = (4, 8)
        with self.assertRaises(ValueError):
            self.layout.resolve_layout(model)


if __name__ == '__main__':
    unittest.main()
