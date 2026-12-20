// Licensed under the MIT License
// https://github.com/craigahobbs/ollama-chat/blob/main/LICENSE

/** @module lib/models */

import {
    Page, argsURL, buttonElements, formatCount, formatDate, formatSize, groupSeparator, linkElements, linkSeparator, linkSpace,
    numberElements, parseDate
} from './util.js';


// The available models JSON URL
const availableURL = 'https://craigahobbs.github.io/ollama-chat/models/models.json';

// The models page's refresh period while downloading, in milliseconds
const refreshMs = 2000;


// A model's Ollama library page URL
const modelURL = (name) => `https://ollama.com/library/${encodeURIComponent(name)}`;


// A download's progress - "42% of 4.7GB"
function downloadProgress({completed, size}) {
    return size === undefined ? '0%' : `${Math.round(100 * completed / size)}% of ${formatSize(size)}`;
}


// The models page's displayed state - the displayed download progress, not its bytes, so a refresh that doesn't change
// what's shown doesn't render the page again
function displayState({model, models, downloading}) {
    return JSON.stringify([model, models, downloading.map((download) => [download.id, downloadProgress(download), download.status])]);
}


// The page's error for a models response - "Failed to get models", with a link to install Ollama
function modelsError(app) {
    const installElements = {'html': 'p', 'elem': linkElements('Click here to install Ollama', 'https://ollama.com/download')};
    app.errorPage('Failed to get models', null, installElements);
}


/**
 * The models page - the downloaded models (select, delete, update), and the models downloading
 *
 * @extends module:lib/util~Page
 */
export class ModelsPage extends Page {
    constructor(app, args) {
        super(app, args);
        this.voiceContext = 'modelsPage';
        this.models = [];
        this.downloading = [];
        this.state = null;
    }


    async render(response = null) {
        const {app, args} = this;
        const {action, actionID} = args;

        // Get the models (unless they're given)
        const modelsResponse = response ?? await app.get('getModels');
        if (this.closed) {
            return;
        }
        if (modelsResponse === null) {
            modelsError(app);
            return;
        }
        const {downloadError, model, models, downloading} = modelsResponse;
        if (downloadError) {
            app.errorPage(downloadError, () => app.render(true));
            return;
        }
        this.models = models;
        this.downloading = downloading;

        // The downloading models
        const title = 'Ollama Chat - Models';
        app.setTitle(title);
        const downloadingElements = downloading.length === 0 ? null : [
            {'html': 'h2', 'elem': {'text': 'Downloading'}},
            {'html': 'table', 'elem': {'html': 'tbody', 'elem': [
                {'html': 'tr', 'elem': [
                    {'html': 'th', 'elem': null},
                    {'html': 'th', 'elem': {'text': 'Model'}},
                    {'html': 'th', 'elem': {'text': 'Progress'}},
                    {'html': 'th', 'elem': {'text': 'Status'}},
                    {'html': 'th', 'elem': null}
                ]},
                downloading.map((download, ixDownload) => ({'html': 'tr', 'elem': [
                    {'html': 'td', 'elem': numberElements(ixDownload)},
                    {'html': 'td', 'elem': {'text': download.id}},
                    {'html': 'td', 'elem': {'text': downloadProgress(download)}},
                    {'html': 'td', 'elem': {'text': download.status}},
                    {'html': 'td', 'elem': buttonElements('Stop', () => this.stopDownload(download.id))}
                ]}))
            ]}}
        ];

        // The downloaded models
        const modelRows = models.map((modelInfo, ixModel) => {
            const {id, name, parameters, size, modified} = modelInfo;
            const selected = action === 'model' && actionID === id;
            return {'html': 'tr', 'elem': [
                {'html': 'td', 'elem': numberElements(ixModel)},
                {'html': 'td', 'elem': buttonElements(id, () => this.selectModel(id))},
                {'html': 'td', 'attr': {'style': 'text-align: right;'}, 'elem': {'text': formatCount(parameters)}},
                {'html': 'td', 'attr': {'style': 'text-align: right;'}, 'elem': {'text': formatSize(size)}},
                {'html': 'td', 'elem': {'text': formatDate(new Date(modified))}},
                {'html': 'td', 'elem': [
                    linkElements(selected ? 'Cancel' : 'Select', argsURL(args, selected ? null : {'action': 'model', 'actionID': id})),
                    !selected ? null : [
                        groupSeparator,
                        buttonElements('Delete', () => this.deleteModel(id)),
                        linkSpace,
                        buttonElements('Update', () => this.downloadModel(id)),
                        linkSpace,
                        linkElements('Info', modelURL(name))
                    ]
                ]}
            ]};
        });

        // Render the page
        app.show([
            {'html': 'p', 'elem': linkElements('Back', '#')},
            {'html': 'h1', 'elem': {'text': title}},
            !model ? null : {'html': 'p', 'elem': [{'html': 'strong', 'elem': {'text': 'Current Model:'}}, {'text': ` ${model}`}]},
            {'html': 'p', 'elem': linkElements('Download Models', argsURL(args, {'view': 'download'}))},
            downloadingElements,
            {'html': 'h2', 'elem': {'text': 'Models'}},
            models.length === 0
                ? {'html': 'p', 'elem': {'text': 'There are no downloaded models.'}}
                : {'html': 'table', 'elem': {'html': 'tbody', 'elem': [
                    {'html': 'tr', 'elem': [
                        {'html': 'th', 'elem': null},
                        {'html': 'th', 'elem': {'text': 'Model'}},
                        {'html': 'th', 'attr': {'style': 'text-align: right;'}, 'elem': {'text': 'Parameters'}},
                        {'html': 'th', 'attr': {'style': 'text-align: right;'}, 'elem': {'text': 'Size'}},
                        {'html': 'th', 'elem': {'text': 'Modified'}},
                        {'html': 'th', 'elem': null}
                    ]},
                    modelRows
                ]}}
        ]);

        // Refresh the page while downloading - rendered again only if what's shown changed
        if (downloading.length > 0) {
            this.state = displayState(modelsResponse);
            this.later(() => this.refresh(), refreshMs);
        }
    }


    async refresh() {
        const response = await this.app.get('getModels');
        if (this.closed) {
            return;
        }
        if (response === null) {
            modelsError(this.app);
        } else if (!response.downloadError && displayState(response) === this.state) {
            this.later(() => this.refresh(), refreshMs);
        } else {
            await this.render(response);
        }
    }


    async selectModel(model) {
        await this.app.post('setModel', {model});
        await this.app.go('#');
    }


    async stopDownload(model) {
        await this.app.post('stopModelDownload', {model});
        await this.app.render(true);
    }


    async deleteModel(model) {
        await this.app.post('deleteModel', {model});
        await this.app.render(true);
    }


    async downloadModel(model) {
        await this.app.post('downloadModel', {model});
        await this.app.go(argsURL(this.args, {'view': 'models'}));
    }


    voiceActions() {
        const {voice} = this.app;
        const item = (items, name, fn) => ({number}) => {
            const found = items[number - 1];
            return found !== undefined ? fn(found) : voice.reply('noItem', {'item': name, number});
        };
        return {
            'selectModel': item(this.models, 'model', ({id}) => this.selectModel(id).then(() => voice.reply('modelSelected'))),
            'deleteModel': item(this.models, 'model', async ({id}) => {
                if (await voice.askYesNo(voice.reply('deleteModel')) !== 'yes') {
                    return voice.reply('notDeleted');
                }
                await this.deleteModel(id);
                return voice.reply('deleted');
            }),
            'updateModel': item(this.models, 'model', ({id}) => this.downloadModel(id).then(() => voice.reply('downloading'))),
            'stopDownload': item(this.downloading, 'download', ({id}) => this.stopDownload(id).then(() => voice.reply('okay')))
        };
    }
}


// The download page's capability filters - [label, value]. "Chat" (the default, except in static mode) hides the models
// that can't chat (decision and embedding models).
const capabilityFilters = [
    ['Chat', 'Chat'], ['All', 'All'], ['Vision', 'vision'], ['Tools', 'tools'], ['Thinking', 'thinking'], ['Embedding', 'embedding'],
    ['Audio', 'audio'], ['Decision', 'decision']
];


// Does a model's capabilities match the capability filter?
function capabilityMatch(capabilities, filterCapability) {
    if (filterCapability === 'All') {
        return true;
    } else if (filterCapability === 'Chat') {
        return !capabilities.includes('decision') && !capabilities.includes('embedding');
    }
    return capabilities.includes(filterCapability);
}


// A model variant's type - "Cloud", "MLX", or "Local"
function variantType(variant) {
    if (variant.cloud) {
        return 'Cloud';
    }
    return variant.mlx ? 'MLX' : 'Local';
}


// Compare models for a sort - by downloads (most first), modified (latest first), or name
function compareModels(sort, model1, model2) {
    const compare = (value1, value2, descending) => {
        if (value1 === value2) {
            return 0;
        }
        return (value1 < value2) === descending ? 1 : -1;
    };
    const downloads = compare(model1.downloads, model2.downloads, true);
    const modified = compare(model1.modified, model2.modified, true);
    const name = compare(model1.name, model2.name, false);
    if (sort === 'Modified') {
        return modified || downloads || name;
    } else if (sort === 'Downloads') {
        return downloads || modified || name;
    }
    return name;
}


/**
 * The model download page - the models available to download, filtered and sorted. In static mode, it's a static web
 * page (GitHub Pages) with no back-end - there's no system info (and so no compatibility filtering), no Back link, and
 * no downloads.
 *
 * @extends module:lib/util~Page
 */
export class DownloadPage extends Page {
    constructor(app, args) {
        super(app, args);
        this.voiceContext = 'downloadPage';
        this.shown = [];
        this.variants = [];
    }


    async render() {
        const {app, args} = this;
        const {staticMode} = app;
        const {action, actionID, filterMonths, filterType, sort} = args;
        const filterCapability = args.filterCapability ?? (staticMode ? 'All' : 'Chat');
        const filterCompatible = !staticMode && args.filterCompatible;

        // Get the system info (none in static mode) - a non-positive memory (-1) is unknown (no compatibility filtering)
        let systemInfo = null;
        if (!staticMode) {
            systemInfo = await app.get('getSystemInfo');
            if (this.closed) {
                return;
            }
            if (systemInfo === null) {
                app.errorPage('Failed to get system info');
                return;
            }
        }
        const totalMemory = systemInfo?.memory ?? 0;
        const memoryKnown = totalMemory > 0;
        const mlxSupported = systemInfo?.mlx ?? false;

        // Get the available models
        const availableModels = await app.get(availableURL);
        if (this.closed) {
            return;
        }
        if (availableModels === null || availableModels.length === 0) {
            app.errorPage('Failed to get available models');
            return;
        }

        // The filters
        const filterLink = (text, value, argName, argValue) => (
            value === argValue ? {'text': text} : linkElements(text, argsURL(args, {[argName]: value}))
        );
        const filterLinks = (label, links) => ({'html': 'p', 'elem': [
            {'html': 'strong', 'elem': {'text': `${label}:`}},
            {'text': ' '},
            links.map((link, ixLink) => [ixLink !== 0 ? linkSeparator : null, link])
        ]});
        const filterElements = [
            filterLinks('Recent', [
                filterLink('1 month', 1, 'filterMonths', filterMonths),
                filterLink('3 months', 3, 'filterMonths', filterMonths),
                filterLink('6 months', 6, 'filterMonths', filterMonths),
                filterLink('All', 0, 'filterMonths', filterMonths)
            ]),
            staticMode ? null : filterLinks('Show', [
                filterLink('Compatible', true, 'filterCompatible', filterCompatible),
                filterLink('All', false, 'filterCompatible', filterCompatible)
            ]),
            filterLinks('Type', ['All', 'Local', 'Cloud', 'MLX'].map((type) => filterLink(type, type, 'filterType', filterType))),
            filterLinks('Capability', capabilityFilters.map(
                ([label, value]) => filterLink(label, value, 'filterCapability', filterCapability)
            )),
            filterLinks('Sort', ['Downloads', 'Modified', 'Name'].map((sortName) => filterLink(sortName, sortName, 'sort', sort)))
        ];

        // The minimum modified date
        const today = new Date();
        const minModified = filterMonths === 0 ? null : new Date(today.getFullYear(), today.getMonth() - filterMonths, today.getDate());

        // The models, filtered - each with its variants of the type filter, and their compatibility
        const shown = [];
        for (const model of [...availableModels].sort((model1, model2) => compareModels(sort, model1, model2))) {
            const capabilities = model.capabilities ?? [];
            const typeVariants = model.variants.filter((variant) => filterType === 'All' || variantType(variant) === filterType);
            const variants = typeVariants.map((variant) => {
                // Cloud variants run in the Ollama cloud; MLX variants need Apple Silicon
                const memoryCompatible = !memoryKnown || variant.parameters <= totalMemory;
                const compatible = variant.cloud || (memoryCompatible && (!variant.mlx || mlxSupported));
                return {...variant, compatible};
            });
            const compatibleVariants = variants.filter((variant) => !filterCompatible || variant.compatible);
            if (variants.length === 0 || (minModified !== null && parseDate(model.modified) < minModified) ||
                compatibleVariants.length === 0 || !capabilityMatch(capabilities, filterCapability)) {
                continue;
            }
            shown.push({model, capabilities, compatibleVariants});
        }
        this.shown = shown;

        // The models
        const modelElements = shown.map(({model, capabilities, compatibleVariants}, ixModel) => {
            const {name} = model;
            const selected = action === 'model' && actionID === name;
            if (selected) {
                this.variants = compatibleVariants;
            }
            const infoLink = linkElements('Info', modelURL(name));
            return [
                {'html': 'h2', 'elem': [staticMode ? null : numberElements(ixModel), {'text': name}]},
                {'html': 'p', 'elem': {'text': model.description}},
                {'html': 'p', 'elem': [
                    {'html': 'strong', 'elem': {'text': 'Variants:'}}, {'text': ` ${compatibleVariants.map(({size}) => size).join(', ')}`},
                    {'html': 'br'},
                    capabilities.length === 0 ? null : [
                        {'html': 'strong', 'elem': {'text': 'Capabilities:'}}, {'text': ` ${capabilities.join(', ')}`},
                        {'html': 'br'}
                    ],
                    {'html': 'strong', 'elem': {'text': 'Downloads:'}}, {'text': ` ${formatCount(model.downloads)}`},
                    {'html': 'br'},
                    {'html': 'strong', 'elem': {'text': 'Modified:'}}, {'text': ` ${model.modified}`}
                ]},
                {'html': 'p', 'elem': staticMode ? infoLink : [
                    linkElements(selected ? 'Cancel' : 'Download', argsURL(args, selected ? null : {'action': 'model', 'actionID': name})),
                    selected ? null : [linkSeparator, infoLink]
                ]},
                !selected || staticMode ? null : compatibleVariants.map((variant, ixVariant) => ({
                    'html': 'p',
                    'attr': {'class': 'variant'},
                    'elem': [numberElements(ixVariant), buttonElements(variant.id, () => this.downloadModel(variant.id))]
                }))
            ];
        });

        // Render the page
        const title = staticMode ? 'Ollama Models' : 'Ollama Chat - Download';
        app.setTitle(title);
        app.show([
            staticMode ? null : {'html': 'p', 'elem': linkElements('Back', argsURL(args, {'view': 'models'}, {'explicit': true}))},
            {'html': 'h1', 'elem': {'text': title}},
            filterElements,
            modelElements
        ]);
    }


    async downloadModel(model) {
        await this.app.post('downloadModel', {model});
        await this.app.go(argsURL(this.args, {'view': 'models'}, {'explicit': true}));
    }


    voiceActions() {
        const {app, args} = this;
        const {voice} = app;
        const filter = (values, said = 'okay') => {
            app.go(argsURL(args, values));
            return voice.reply(said);
        };
        return {
            'showModel': ({number}) => {
                const shown = this.shown[number - 1];
                if (shown === undefined) {
                    return voice.reply('noItem', {'item': 'model', number});
                }
                app.go(argsURL(args, {'action': 'model', 'actionID': shown.model.name}));
                return voice.reply('chooseVariant');
            },
            'downloadVariant': ({number}) => {
                const variant = this.variants[number - 1];
                if (args.action !== 'model' || variant === undefined) {
                    return voice.reply('noItem', {'item': 'variant', number});
                }
                return this.downloadModel(variant.id).then(() => voice.reply('downloading'));
            },
            'sortModels': ({sortBy}) => filter({'sort': sortBy}),
            'filterModels': ({modelFilter}) => {
                if (modelFilter === 'All') {
                    return filter({'filterType': 'All', 'filterCapability': 'All', 'filterCompatible': false, 'filterMonths': 0});
                } else if (modelFilter === 'Compatible') {
                    return filter({'filterCompatible': true});
                } else if (['Local', 'Cloud', 'MLX'].includes(modelFilter)) {
                    return filter({'filterType': modelFilter});
                }
                return filter({'filterCapability': modelFilter === 'Chat' ? 'Chat' : modelFilter.toLowerCase()});
            },
            'recentModels': ({recent}) => filter({'filterMonths': Number(recent)}),
            'resetFilters': () => filter(
                {'filterType': null, 'filterCapability': null, 'filterCompatible': null, 'filterMonths': null, 'sort': null}
            )
        };
    }
}
