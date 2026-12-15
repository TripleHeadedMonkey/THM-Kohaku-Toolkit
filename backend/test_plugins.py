from plugins import Registry, Translator
from train_translators import TRAIN_TRANSLATORS

def main():
    registry = Registry()
    registry.register(Translator('demo', lambda config: {'x': config['x']}))
    assert registry.get('demo').translate({'x':3}) == {'x':3}
    try: registry.register(Translator('demo', lambda c:c)); raise AssertionError('duplicate accepted')
    except ValueError: pass
    try: registry.get('missing'); raise AssertionError('unknown plugin accepted')
    except ValueError: pass
    assert 'automagic3' in TRAIN_TRANSLATORS.names()
    print('explicit extension registration, collision and unknown checks passed')

if __name__ == '__main__': main()
