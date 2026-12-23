import json
from pathlib import Path
import subprocess
import sys
import unittest

import kohaku_workflows as menu


class WorkflowMenu(unittest.TestCase):
    def test_every_skill_has_a_card_with_tradeoffs(self):
        cards = menu.get_catalog()
        self.assertEqual(set(cards), {p.name.removeprefix('kohaku-') for p in
                                      (menu.ROOT / '.agents' / 'skills').iterdir() if (p / 'SKILL.md').is_file()})
        for key, card in cards.items():
            self.assertTrue((menu.ROOT / menu.skill_path(key)).is_file())
            options = card['options']
            self.assertGreaterEqual(len(options), 2)
            self.assertEqual(len({item['id'] for item in options}), len(options))
            for item in options:
                self.assertTrue(all(item[k] for k in ('effect', 'time', 'tradeoff')))
                self.assertIn(item['status'], {'shipped', 'pilot', 'planned', 'experimental', 'requires-capability'})

    def run_cli(self, *args, **opts):
        return subprocess.run([sys.executable, '-B', str(menu.ROOT/'kohaku_workflows.py'), *args],
                              text=True, capture_output=True, **opts)

    def test_agent_discovers_and_plans_without_claiming_timing(self):
        listed = json.loads(self.run_cli('--format', 'json', 'list', check=True).stdout)
        self.assertEqual(listed['schema'], 'kohaku.workflow-options.v1')
        self.assertEqual(len(listed['workflows']), 14)
        candidate = json.loads(self.run_cli('--format', 'json', 'plan', 'face-boost', 'face-description', check=True).stdout)
        self.assertEqual(candidate['selected']['status'], 'planned')
        self.assertIn('Not runnable', candidate['next'])
        self.assertTrue(candidate['read_only'])
        self.assertIsNone(candidate['runtime_estimate'])
        self.assertNotEqual(self.run_cli('plan', 'face-boost', 'launch').returncode, 0)

    def test_interactive_returns_to_menu_and_selects_second_workflow(self):
        output = self.run_cli('guide', input='advanced\ncaption-prep\n1\n\n\nback\nface-boost\n2\nquit\n',check=True).stdout
        self.assertIn('Verify', output.replace('verify', 'Verify'))
        self.assertIn('Not runnable', output)
        self.assertEqual(output.count('Nothing was changed or queued.'), 2)


    def test_simple_is_balanced_and_skips_routine_questions(self):
        simple = json.loads(self.run_cli('--format', 'json', 'recommend', 'caption-prep', check=True).stdout)
        self.assertEqual(simple['selected']['id'], 'both')
        self.assertIn('without routine optional questions', simple['next'])
        result = self.run_cli('guide', input='simple\ncaption-prep\nquit\n', check=True).stdout
        self.assertIn('Why this choice', result)
        self.assertNotIn('Answer (Enter to defer', result)

    def test_simple_does_not_swap_a_different_kind_of_face_boost(self):
        simple = json.loads(self.run_cli('--format', 'json', 'recommend', 'face-boost', check=True).stdout)
        self.assertIsNone(simple['selected'])
        self.assertEqual(simple['status'], 'needs_scope')


if __name__ == '__main__':
    unittest.main()
