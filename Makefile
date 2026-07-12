.PHONY: help

help:
	@echo "Usage: make <week>.<lesson>   e.g. make 1.2  ->  uv run python week01/lesson02/main.py"

%:
	@week=$$(echo $@ | cut -d. -f1); \
	lesson=$$(echo $@ | cut -d. -f2); \
	dir=$$(printf "learning/week%02d/lesson%02d" $$week $$lesson); \
	if [ ! -d $$dir ]; then \
		echo "No such directory: $$dir"; \
		exit 1; \
	fi; \
	files=$$(find $$dir -maxdepth 1 -name "*.py"); \
	count=$$(echo "$$files" | grep -c .); \
	if [ $$count -eq 0 ]; then \
		echo "No .py file found in $$dir"; \
		exit 1; \
	elif [ $$count -gt 1 ]; then \
		echo "Multiple .py files found in $$dir, expected one:"; \
		echo "$$files"; \
		exit 1; \
	fi; \
	uv run python $$files
