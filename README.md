# ollama-chat

[![PyPI - Status](https://img.shields.io/pypi/status/ollama-chat)](https://pypi.org/project/ollama-chat/)
[![PyPI](https://img.shields.io/pypi/v/ollama-chat)](https://pypi.org/project/ollama-chat/)
[![GitHub](https://img.shields.io/github/license/craigahobbs/ollama-chat)](https://github.com/craigahobbs/ollama-chat/blob/main/LICENSE)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/ollama-chat)](https://pypi.org/project/ollama-chat/)
[![Responsible Maintenance](https://craigahobbs.github.io/responsible-maintenance/badge.svg)](https://craigahobbs.github.io/responsible-maintenance/)

**Ollama Chat** is a conversational AI chat client that uses [Ollama](https://ollama.com) to
interact with local large language models (LLMs) entirely offline. Ideal for AI enthusiasts,
developers, or anyone wanting private, offline LLM chats.


## Features

- Chat with local large language models (LLMs) entirely offline
- ***Prompt Commands*** to include files, images, and URL content
- ***Conversation Templates*** for repeating prompts with variable substitutions
- Browse, download, monitor, and select local models directly in the app
- Multiple concurrent chats
- Show/hide thinking of reasoning models
- Regenerate the most recent conversation response
- Delete the most recent conversation exchange
- View responses as Markdown or text
- Read responses aloud with offline speech synthesis
- ***Conversation Mode*** - talk with the model hands-free: say a message, hear its response
- ***Voice Control*** - use the whole app by voice, with offline speech recognition
- Save conversations as Markdown text
- Start a conversation or template from the command line
- Platform independent - tested on macOS, Windows, and Linux


## Installation

To get up and running with Ollama Chat follow these steps:

1. Install [Ollama](https://ollama.com/download)

2. Install Ollama Chat

   **macOS and Linux**

   ~~~
   python3 -m venv $HOME/venv --upgrade-deps
   . $HOME/venv/bin/activate
   pip install ollama-chat
   ~~~

   **Windows**

   ~~~
   python3 -m venv %USERPROFILE%\venv --upgrade-deps
   %USERPROFILE%\venv\Scripts\activate
   pip install ollama-chat
   ~~~


## Start Ollama Chat

To start Ollama Chat, open a terminal prompt and follow the steps for your OS. When you start Ollama
Chat, a web browser is launched and opens the Ollama Chat application.

By default, a configuration file, "ollama-chat.json", is created in the user's home directory.

### macOS and Linux

~~~
. $HOME/venv/bin/activate
ollama-chat
~~~

### Windows

~~~
%USERPROFILE%\venv\Scripts\activate
ollama-chat
~~~


### Start a Conversation from the Command Line

To start a conversation from the command line, use the `-m` argument:

~~~
ollama-chat -m "Why is the sky blue?"
~~~


### Start a Template from the Command Line

To start a named template from the command line, use the `-t` and `-v` arguments:

~~~
ollama-chat -t askAristotle -v question "Why is the sky blue?"
~~~


## Add a Desktop Launcher

To add a desktop launcher, follow the steps for your OS.


### macOS

In Finder, locate the "ollama-chat" executable and drag-and-drop it into the lower portion of the
Dock.


### Windows

In File Explorer, locate the "ollama-chat" executable, right-click it, and select "Pin to Start".


### GNOME (Linux)

1. Copy the following Ollama Chat desktop file contents:

   ~~~
   [Desktop Entry]
   Name=Ollama Chat
   Exec=sh -c "$HOME/venv/bin/ollama-chat"
   Type=Application
   Icon=dialog-information
   Terminal=true
   Categories=Utility;
   ~~~

2. Create the Ollama Chat desktop file and paste the contents:

   ~~~
   nano $HOME/.local/share/applications/ollama-chat.desktop
   ~~~

3. Update the "Exec" path, if necessary, and save


## Conversation Templates

Conversation Templates allow you to repeat a sequence of prompts. Templates can include variable
substitutions in the title text and the prompt text (e.g., `{{var}}`).


### Create a Template

There are two ways to create a template:

- Click "Add Template" from the home page
- Click "Template" on a conversation page


### Run a Template

To run a template, click on its title on the home page. If the template has any variables, the user
is prompted for their values prior to running the template. When a template runs, a new conversation
is created and each prompt is entered in sequence.


### Edit a Template

To edit a template, from the home page, click "Select" on the template you want to edit, and then
click "Edit". On the template editor page you can update the template's title, set its name, add or
remove variables, and add or remove prompts.


## Voice Control and Conversation Mode

Ollama Chat can be used by voice, entirely offline - speech recognition and speech synthesis run in the
browser page, and no audio leaves your computer.


### Voice Control

To turn on voice control, click the microphone button in the page's upper-right corner (the browser
asks to use the microphone). Then say "help" at any time to hear what you can say there. Click the
"?" button for the voice panel, which lists what you can say on the current page.

Each page has its own commands - those of its links and buttons - and some work anywhere. While
voice control is on, the lists are numbered, so you can say, for example:

- on the home page: "open conversation 2", "run template 1", "delete conversation 3" (it asks first),
  "choose a model", or "start a new conversation"
- on the models page: "select model 4" or "download models"
- on a conversation: "read it aloud", "pause", "read faster", "change the voice", "stop",
  "regenerate the response", "show the thinking", or "rename the conversation"
- anywhere: "go home", "go back", "scroll down", "scroll to the top", "dictate a message", "send it",
  or "stop listening" (to turn off voice control)

A command can be said as its link or button says it ("start conversation", "regenerate response").

You can talk over a spoken reply or a response being read aloud - a command acts at once. Say "stop"
(or "cancel", "be quiet", "enough") over a spoken reply, such as help, to stop it - and only it. But
another command the page is saying is taken for its own voice ("send it" while help lists it) - say
it when the reply ends. With a message in the prompt, help starts with how to send it. If the page
hears itself on your speakers, use headphones.


### Conversation Mode

Conversation mode is a hands-free conversation with the model. To start it, click the conversation
mode button beside a conversation's send button, or say "start conversation mode" on a conversation
page. Then:

1. Say your message - when you stop speaking, it's sent to the model
2. The model's response is read aloud as it's generated
3. When the response has been read, say your next message

While a response is read, say "stop" to interrupt it. Say "end conversation mode" (or click "End")
to end it - leaving the conversation ends it, too.

Conversation mode's first message tells the model what's happening, along with what you said: that
you're talking by voice, that speech recognition makes mistakes it should sound out (the words you
most likely said, from their sounds), and that its responses are read aloud, so it should answer
briefly in plain spoken sentences. After conversation mode, the next message you type tells the model
it's over, so it responds as it normally would. A message shows its instructions under "Instructions
to the model".


## Prompt Commands

Ollama Chat supports special **prompt commands** that allow you to include files, images, and URL
content in your prompt, among other things. The following prompt commands are available:

- `/file` - include a file

  ```
  /file README.md
  ```

- `/image` - include an image

  ```
  /image image.jpeg
  ```

- `/dir` - include files from a directory

  ```
  /dir src/ollama_chat py
  ```

- `/url` - include a URL resource

  ```
  /url https://craigahobbs.github.io/ollama-chat/README.md
  ```

- `/do` - execute a conversation template by name

  ```
  /do city-report -v CityState "Seattle, WA"
  ```

- `/?` - list available prompt commands

  ```
  /?
  ```

To get prompt command help use the `-h` option:

```
/file -h
```


## Ollama Models

[Browse the models available to download with Ollama](https://craigahobbs.github.io/ollama-chat/models.html)


## File Format and API Documentation

[Ollama Chat File Format](https://craigahobbs.github.io/ollama-chat/api.html#var.vName='OllamaChatConfig')

[Ollama Chat API](https://craigahobbs.github.io/ollama-chat/api.html)


## Development

This package is developed using [python-build](https://github.com/craigahobbs/python-build#readme).
Its front-end (`src/ollama_chat/static/`) is a JavaScript package developed using
[javascript-build](https://github.com/craigahobbs/javascript-build#readme).
