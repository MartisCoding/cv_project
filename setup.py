from pathlib import Path

from setuptools import find_packages, setup


PROJECT_ROOT = Path(__file__).parent
README = PROJECT_ROOT / "README.md"


setup(
    name="cv_project",
    version="0.1.0",
    description="Computer vision project template for object detection experiments",
    long_description=README.read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    package_dir={"": "src"},
    packages=find_packages("src"),
    include_package_data=True,
    install_requires=[],
)
