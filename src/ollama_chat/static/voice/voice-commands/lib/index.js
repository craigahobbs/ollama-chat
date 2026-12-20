// voice-commands - voice commands for web pages: speech recognition in the page (PicoHear), its words matched to a
// site's commands
//
//   VoiceCommands (lib/voice.js) - the microphone, the hearing, and the site's commands, questions, and dictation
//   Responses (lib/responses.js) - what the site says back, in its styles
//   spokenHelp (lib/chooser.js) - what can be said, for a context and a question (VoiceCommands' help())
//
// The compiler (tools/compileCommands.js - voice-commands-compile) makes a site's commands module from its
// commands.json.

export {Responses} from './responses.js';
export {VoiceCommands} from './voice.js';
export {spokenHelp} from './chooser.js';
