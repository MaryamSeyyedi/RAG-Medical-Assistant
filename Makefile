PYTHON := python3
CONDA := conda
CONDA_ENV := rag_env
PROJECT_NAME := medical-assistant
SRC_DIR := src/medicalassistant

help:
	@echo "Medical Assistant RAG - Available Commands:"
	@echo "================================="


conda-create:
	@echo "Creating conda environment: $(CONDA_ENV)..."
	$(CONDA) create -n $(CONDA_ENV) python=3.10 -y
	@echo "Conda environment created! Activate with: conda activate $(CONDA_ENV)"


check-prerequisites: 
	@command -v python >/dev/null 2>&1 || { echo -e "Python is not installed"; exit 1; }
	@command -v conda >/dev/null 2>&1 || { echo -e "Conda is not installed"; exit 1; }
	@command -v git >/dev/null 2>&1 || { echo -e "Git is not installed"; exit 1; }
	

conda-install: conda-create
	$(CONDA) run -n $(CONDA_ENV) pip install --upgrade pip
	$(CONDA) run -n $(CONDA_ENV) pip install -r requirements.txt


setup: 
	$(MAKE) check-prerequisites
	$(MAKE) conda-create
	$(MAKE) conda-install


lint:
	@echo "Running pylint..."
	pylint $(SRC_DIR)

format:
	@echo "Formatting code..."
	black $(SRC_DIR)
	isort $(SRC_DIR)

format-check:
	@echo "Checking code formatting..."
	black --check $(SRC_DIR)
	isort --check-only $(SRC_DIR)

info:
	@echo "Python Version: $$($(PYTHON) --version)"
	@echo "Project Structure:"
	@tree -L 2 -I '__pycache__|*.pyc|.git' || ls -la