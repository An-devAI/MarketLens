"""Deployment entry point. Default startup is the read-only public demo."""

from marketlens.web import entrypoint

if __name__ == '__main__':
    entrypoint()
