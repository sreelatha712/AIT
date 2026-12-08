import setuptools
from Cython.Build import cythonize

setuptools.setup(
    ext_modules=cythonize("GenerateScenarios.py", compiler_directives={'language_level': "3"})
)