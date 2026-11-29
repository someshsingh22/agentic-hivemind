import json
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

from ssh.categorize import run as categorize
from ssh.dedup import cluster, dedup


class SourceColumnTests(unittest.TestCase):
    def test_exact_source_sets_and_existing_gates(self):
        cases = [
            ([0, 1], ['binary', 'binary'], [['argument'], ['argument']], True),
            ([0, 1], ['binary', 'binary'], [['argument'], ['OC_comments']], False),
            ([0, 1], ['binary', 'binary'], [['argument'], ['argument', 'title']], False),
            ([0, 1], ['binary', 'binary'], [['argument', 'title'], ['title', 'argument']], True),
            ([0, 0], ['binary', 'binary'], [['argument'], ['argument']], False),
            ([0, 1], ['binary', 'numeric'], [['argument'], ['argument']], False),
        ]
        for owners, dtypes, sources, merge in cases:
            with self.subTest(owners=owners, dtypes=dtypes, sources=sources):
                labels = cluster(np.ones((2, 1)), np.array(owners), np.array(dtypes), sources, 0.25)
                self.assertEqual(bool(labels[0] == labels[1]), merge)

    def test_complete_linkage_does_not_chain_similar_pairs(self):
        angles = np.array([0, 30, 60]) * np.pi / 180
        vectors = np.column_stack((np.cos(angles), np.sin(angles)))
        labels = cluster(vectors, np.arange(3), np.array(['numeric'] * 3), [['argument']] * 3, 0.25)
        self.assertNotEqual(labels[0], labels[2])

    def test_cli_dedup_preserves_sources_and_rewrites_tests(self):
        decomposed = []
        for i, sources in enumerate([['title', 'argument'], ['argument', 'title'], ['OC_comments']]):
            name = f'feature_{i}'
            decomposed.append({'id': i, 'hypothesis': f'Hypothesis {i}', 'features': [
                {'name': name, 'dtype': 'binary', 'definition': 'Measurement', 'source_columns': sources,
                 'kind': 'code' if i == 0 else 'prompt', 'spec': 'Measure content.'}
            ], 'h0': f'{name} has no effect', 'h1': f'{name} has an effect', 'rhs': name,
                'term': name, 'sign': '+', 'note': ''})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / 'cmv'
            output.mkdir()
            (output / 'decomposed.json').write_text(json.dumps({'decomposed': decomposed}))
            (root / 'env.yaml').write_text(yaml.safe_dump({'name': 'cmv', 'target': 'delta', 'group': 'post_id'}))
            config = {'out': directory, 'embedding': {}, 'dedup': {'threshold': 0.25}}
            (root / 'config.yaml').write_text(yaml.safe_dump(config))
            commands = {}
            with patch('fire.Fire', side_effect=commands.update):
                runpy.run_module('ssh.__main__', run_name='__main__')
            with patch('ssh.dedup.embed', return_value=np.ones((3, 1))):
                summary = commands['dedup'](str(root / 'env.yaml'), config=str(root / 'config.yaml'))
            plan = json.loads((output / 'plan.json').read_text())
        self.assertEqual(summary['features_unique'], 2)
        self.assertEqual(plan['features'][0]['source_columns'], ['title', 'argument'])
        self.assertEqual(plan['features'][0]['members'][1]['source_columns'], ['argument', 'title'])
        self.assertEqual(plan['hypotheses'][0]['formula'], plan['hypotheses'][1]['formula'])
        self.assertNotEqual(plan['hypotheses'][0]['formula'], plan['hypotheses'][2]['formula'])
        self.assertEqual(plan['features'][0]['members'][1]['kind'], 'prompt')

    def test_missing_sources_are_not_guessed_or_embedded(self):
        with patch('ssh.dedup.embed') as embed:
            with self.assertRaisesRegex(KeyError, 'source_columns'):
                dedup([{'id': 0, 'features': [{'name': 'old_feature'}]}], {}, {})
            embed.assert_not_called()

    def test_categorizer_delivers_source_schema_and_saves_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'hypotheses.json').write_text(json.dumps({'hypotheses': ['Argument length predicts change.']}))
            (root / 'data.csv').write_text('argument,delta\nExample,1\n')
            (root / 'overview.yaml').write_text(yaml.safe_dump({
                'target_column_name': 'delta', 'data': {'dataset_description': 'argument is OP text.'}
            }))

            def submit(task, system, home, cfg, schema, out):
                response_schema = json.loads(schema.read_text())
                feature_schema = response_schema['properties']['features']['items']
                self.assertIn('source_columns', feature_schema['required'])
                self.assertEqual(feature_schema['properties']['source_columns']['items']['type'], 'string')
                constructs = {'surface_features': ['argument length'], 'theoretical_construct': 'Argument length',
                              'secondary_constructs': [], 'domain': 'unspecified',
                              'queries': ['argument length view change'] * 5}
                self.assertEqual(set(response_schema['required']), {'constructs', 'features'})
                self.assertEqual(set(response_schema['properties']['constructs']['required']), set(constructs))
                self.assertIn('Argument length predicts change.', system)
                out.write_text(json.dumps({'constructs': constructs, 'features': [{'name': 'word_count', 'dtype': 'numeric',
                    'definition': 'argument: word count', 'source_columns': ['argument'],
                    'kind': 'code', 'spec': 'Count words in argument.'}]}))

            with patch('ssh.categorize.pi_home', return_value=root), patch('ssh.categorize.agent', side_effect=submit):
                result = categorize(root / 'hypotheses.json', root / 'data.csv', root / 'overview.yaml',
                                    {'seed': 0, 'agent': {'workers': 1}}, 1, root / 'output')
            saved = json.loads((Path(result['out']) / 'categorized.json').read_text())
            self.assertEqual(saved['categorized'][0]['features'][0]['source_columns'], ['argument'])
            self.assertEqual(saved['categorized'][0]['constructs']['theoretical_construct'], 'Argument length')
            self.assertEqual(saved['categorized'][0]['hypothesis'], 'Argument length predicts change.')
            self.assertEqual(saved['categorized'][0]['id'], 0)


if __name__ == '__main__':
    unittest.main()
