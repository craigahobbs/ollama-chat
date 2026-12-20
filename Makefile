# Licensed under the MIT License
# https://github.com/craigahobbs/ollama-chat/blob/main/LICENSE


# Download python-build
PYTHON_BUILD_DIR ?= ../python-build
define WGET
ifeq '$$(wildcard $(notdir $(1)))' ''
$$(info Downloading $(notdir $(1)))
$$(shell [ -f $(PYTHON_BUILD_DIR)/$(notdir $(1)) ] && cp $(PYTHON_BUILD_DIR)/$(notdir $(1)) . || $(call WGET_CMD, $(1)))
endif
endef
WGET_CMD = if command -v wget >/dev/null 2>&1; then wget -q -c $(1); else curl -f -Os $(1); fi
$(eval $(call WGET, https://craigahobbs.github.io/python-build/Makefile.base))
$(eval $(call WGET, https://craigahobbs.github.io/python-build/pylintrc))


# Set gh-pages source
GHPAGES_SRC := build/doc/


# Include python-build
include Makefile.base


# The maintainer's own packages are exempt from the minimum release age
RELEASE_AGE_EXCLUDE := chisel schema-markdown


# Measure the models scraper's coverage, too
COVERAGE_ARGS := $(COVERAGE_ARGS) --source src/,static/models/


# Disable pylint docstring warnings
PYLINT_ARGS := $(PYLINT_ARGS) static/models --disable=missing-class-docstring --disable=missing-function-docstring --disable=missing-module-docstring


# Don't delete models.json in gh-pages branch
GHPAGES_RSYNC_ARGS := --exclude='models/models.json'


help:
	@echo "            [run|test-app]"


clean:
	rm -rf Makefile.base pylintrc
	$(MAKE) -C src/ollama_chat/static clean


lint:
	$(DEFAULT_VENV_PYTHON) -m pylint $(PYLINT_ARGS) static/models/models.py


doc:
	rm -rf $(GHPAGES_SRC)
	mkdir -p $(GHPAGES_SRC)
	cp -R \
		README.md \
		static/* \
		src/ollama_chat/static/lib \
		src/ollama_chat/static/ollamaChat.css \
		src/ollama_chat/static/ollamaChat.smd \
		src/ollama_chat/static/responses.json \
		$(GHPAGES_SRC)


# The front-end's JavaScript tests - the front-end is a javascript-build package
.PHONY: test-app
commit: test-app
test-app:
	$(MAKE) -C src/ollama_chat/static commit


.PHONY: run
run: $(DEFAULT_VENV_BUILD)
	$(DEFAULT_VENV_BIN)/ollama-chat$(if $(ARGS), $(ARGS))
