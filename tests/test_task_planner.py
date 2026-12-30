import unittest
from restart.task_planner import build_plan

class TaskPlannerTests(unittest.TestCase):
    def test_preserves_user_requirements(self):
        plan = build_plan(title='Write research report', category='Study',
                          instructions='- Include an introduction\n- Compare two theories',
                          blocker='It feels too big or overwhelming', total_minutes=120,
                          available_minutes=10)
        self.assertEqual(plan['instructions'], ['Include an introduction', 'Compare two theories'])
        self.assertTrue(any('Include an introduction' in step['action'] for step in plan['steps']))

    def test_strategy_changes_with_blocker(self):
        a = build_plan(title='Finish project', blocker="I'm worried I won't do it well")
        b = build_plan(title='Finish project', blocker="I don't have enough time")
        self.assertNotEqual(a['strategy']['name'], b['strategy']['name'])

    def test_first_action_respects_available_time(self):
        plan = build_plan(title='Study biology', blocker='It feels too big or overwhelming', available_minutes=5)
        self.assertLessEqual(plan['first_minutes'], 5)

if __name__ == '__main__':
    unittest.main()
