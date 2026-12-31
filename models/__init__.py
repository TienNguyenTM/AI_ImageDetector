from .clip_models import CLIPModel


def get_model(name):
    assert name.startswith("CLIP:"), name
    return CLIPModel(name[5:])
