"""Built-in train translation registration, isolated from web and runner code."""
from aitk_bridge import translate_train
from plugins import Registry, Translator

TRAIN_TRANSLATORS = Registry()
for name in ('automagic3', 'adamw', 'adamw8bit', 'prodigy'):
    TRAIN_TRANSLATORS.register(Translator(
        name=name, translate=translate_train,
        description='Initial MOSS flow-matching / AI Toolkit sigmoid settings subset',
    ))


def translate(train):
    name = train.get('optimizer')
    if not isinstance(name, str):
        raise ValueError('A training optimizer is required')
    return TRAIN_TRANSLATORS.get(name.lower()).translate(train)
