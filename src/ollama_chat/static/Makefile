# Licensed under the MIT License
# https://github.com/craigahobbs/ollama-chat/blob/main/LICENSE

# The Ollama Chat front-end - a javascript-build package within the Python package's statics (the root Makefile's
# "make commit" runs its gate, too)


# Download javascript-build
JAVASCRIPT_BUILD_DIR ?= ../../../../javascript-build
define WGET
ifeq '$$(wildcard $(notdir $(1)))' ''
$$(info Downloading $(notdir $(1)))
$$(shell [ -f $(JAVASCRIPT_BUILD_DIR)/$(notdir $(1)) ] && cp $(JAVASCRIPT_BUILD_DIR)/$(notdir $(1)) . || $(call WGET_CMD, $(1)))
endif
endef
WGET_CMD = if command -v wget >/dev/null 2>&1; then wget -q -c $(1); else curl -f -Os $(1); fi
$(eval $(call WGET, https://craigahobbs.github.io/javascript-build/Makefile.base))
$(eval $(call WGET, https://craigahobbs.github.io/javascript-build/jsdoc.json))


# No gh-pages - the root package publishes the site
GHPAGES_SRC :=


# Include javascript-build
USE_JSDOM := 1
include Makefile.base


# The maintainer's own packages are exempt from the minimum release age
RELEASE_AGE_EXCLUDE := bare-script element-model markdown-up picovox


# The vendored voice files (voice/) aren't measured - the tests import them, too
C8_ARGS := $(C8_ARGS) --exclude '**/voice/**'


clean:
	rm -rf Makefile.base jsdoc.json


help:
	@echo '            [voice]'


# The voice files (voice/) - voice-commands' library, and PicoHear (its library and model), copied from their checkouts
# beside this repository (neither is published), and the commands (commands.json) compiled with voice-commands' compiler
VOICE_COMMANDS_DIR ?= ../../../../voice-commands
PICOHEAR_DIR ?= ../../../../picohear
VOICE_COMMANDS_LIB := audio.js capture.js chooser.js hearing.js listener.js responses.js voice.js worker.js
PICOHEAR_MODEL := picohear.safetensors words.bin README.md

.PHONY: voice
voice:
	$(MAKE) -C $(VOICE_COMMANDS_DIR) build/npm.build
	rm -rf voice/voice-commands voice/picohear voice/commands.js
	mkdir -p voice/voice-commands/lib voice/picohear/lib voice/picohear/model
	cp $(addprefix $(VOICE_COMMANDS_DIR)/lib/,$(VOICE_COMMANDS_LIB)) voice/voice-commands/lib/
	cp $(VOICE_COMMANDS_DIR)/LICENSE voice/voice-commands/
	cp $(PICOHEAR_DIR)/lib/*.js voice/picohear/lib/
	cp $(addprefix $(PICOHEAR_DIR)/model/,$(PICOHEAR_MODEL)) voice/picohear/model/
	cp $(PICOHEAR_DIR)/LICENSE voice/picohear/
	$(NODE_SHELL) node $(VOICE_COMMANDS_DIR)/tools/compileCommands.js commands.json voice/commands.js
