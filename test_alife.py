import unittest
from unittest.mock import patch
import alife as a


class Habitat(unittest.TestCase):
    def test_predation(self):
        field = a.Field()
        fox = a.Animal(0)
        field.add_fox(fox)
        for _ in range(2):
            r = a.Animal(0)
            r.x, r.y = fox.x, fox.y
            field.add_rabbit(r)
        field.fox_eat()
        self.assertEqual((fox.eaten, field.num_rabbits()), (2,0))

    def test_history(self):
        f = a.Field()
        f.generation()
        with patch.object(a.plt, 'show'):
            f.history()
        self.assertEqual(len(f.nrabbits),1)
        self.assertEqual(f.ngrass,[a.SIZE**2])
