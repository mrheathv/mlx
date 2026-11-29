import Foundation

@MainActor
final class GenerationViewModel: ObservableObject {
    enum Phase: Equatable {
        case idle
        case loadingModel
        case generating(step: Int, totalSteps: Int, elapsedSeconds: Double)
        case finishing
        case failed(message: String)
    }

    @Published var prompt: String = ""
    @Published var negativePrompt: String = ""
    @Published var parameters: GenerationParameters
    @Published private(set) var phase: Phase = .idle
    @Published var pendingMemoryWarning: MemoryGuard.Assessment?
    @Published private(set) var lastCompletedEntries: [HistoryEntry] = []
    /// Photo to edit: an imported copy in the history store's EditSources
    /// directory. nil means plain text-to-image.
    @Published private(set) var editPhotoURL: URL?
    @Published private(set) var editPhotoError: String?
    private var editPhotoPixels: (width: Int, height: Int)?

    let modelManager: ModelManager
    private let client: InferenceBackendClient
    private let historyStore: HistoryStore
    private let memoryGuard = MemoryGuard()
    private var generationStartedAt: Date?
    private var activeTask: Task<Void, Never>?
    private var activeRequestId: UUID?

    init(modelManager: ModelManager, client: InferenceBackendClient, historyStore: HistoryStore) {
        self.modelManager = modelManager
        self.client = client
        self.historyStore = historyStore
        self.parameters = GenerationParameters(
            steps: 4, guidanceScale: 1.0, width: 1024, height: 1024,
            batchSize: 1, seed: UInt32.random(in: 0...UInt32.max), seedLocked: false
        )
    }

    /// Loads a past generation's settings back into the form (gallery
    /// "reuse"), including the original photo if it was an edit.
    func reuse(_ entry: HistoryEntry) {
        modelManager.selectedModelId = entry.modelId
        prompt = entry.prompt
        negativePrompt = entry.negativePrompt
        parameters = entry.parameters
        replaceEditPhoto(with: historyStore.sourceImageURL(for: entry), pixels: nil)
    }

    /// Imports the photo and switches the output shape to the one closest
    /// to it, keeping the chosen Size.
    func setEditPhoto(from url: URL) {
        do {
            let imported = try historyStore.importSourceImage(from: url)
            replaceEditPhoto(with: imported.url, pixels: (imported.width, imported.height))
            let size = AspectRatioPreset.preset(width: parameters.width, height: parameters.height)?.1 ?? .standard
            let dims = AspectRatioPreset.nearest(width: imported.width, height: imported.height).dimensions(size)
            parameters.width = dims.width
            parameters.height = dims.height
        } catch {
            editPhotoError = error.localizedDescription
        }
    }

    func clearEditPhoto() {
        replaceEditPhoto(with: nil, pixels: nil)
    }

    /// True when a photo is attached but the selected model can't edit.
    var editPhotoNeedsEditingModel: Bool {
        editPhotoURL != nil && !(modelManager.selectedModel?.supportsEditing ?? false)
    }

    private func replaceEditPhoto(with url: URL?, pixels: (width: Int, height: Int)?) {
        if let previous = editPhotoURL, previous != url {
            historyStore.discardSourceIfUnreferenced(previous)
        }
        editPhotoURL = url
        editPhotoPixels = pixels
        editPhotoError = nil
    }

    /// Steps and guidance are model-specific, so they reset to the new
    /// model's defaults; shape, size, batch size and seed carry over.
    func onModelSelected() {
        guard let model = modelManager.selectedModel else { return }
        let defaults = GenerationParameters.defaults(for: model)
        parameters.steps = defaults.steps
        parameters.guidanceScale = defaults.guidanceScale
    }

    var canSubmit: Bool {
        guard case .idle = phase else {
            if case .failed = phase { return true }
            return false
        }
        return !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            && modelManager.selectedModel != nil
            && !editPhotoNeedsEditingModel
    }

    func submit(forceIgnoreMemoryWarning: Bool = false) {
        guard let model = modelManager.selectedModel else { return }

        let editPhotoPath = model.supportsEditing ? editPhotoURL?.path : nil

        if !forceIgnoreMemoryWarning {
            // A reused edit's photo size isn't known until re-picked, so
            // assume the reference is at mflux's 1 MP cap.
            let referenceMegapixels = editPhotoPath == nil
                ? 0
                : editPhotoPixels.map { Double($0.width * $0.height) / 1_000_000 } ?? MemoryGuard.maxReferenceMegapixels
            let assessment = memoryGuard.assess(
                model: model,
                width: parameters.width,
                height: parameters.height,
                referenceMegapixels: referenceMegapixels
            )
            if !assessment.isLikelyToFit {
                pendingMemoryWarning = assessment
                return
            }
        }

        let request = GenerationRequest(
            modelId: model.id,
            prompt: prompt,
            negativePrompt: model.supportsNegativePrompt ? negativePrompt : "",
            parameters: parameters,
            sourceImagePath: editPhotoPath
        )
        activeRequestId = request.id
        phase = .loadingModel
        generationStartedAt = Date()
        lastCompletedEntries = []

        activeTask = Task {
            let outputDirectory = historyStore.imagesDirectory
            do {
                for try await update in client.generate(request, outputDirectory: outputDirectory) {
                    switch update {
                    case .modelLoading:
                        phase = .loadingModel
                    case let .progress(step, totalSteps, elapsedSeconds):
                        phase = .generating(step: step, totalSteps: totalSteps, elapsedSeconds: elapsedSeconds)
                    case let .completed(images, generationSeconds):
                        phase = .finishing
                        persist(images: images, request: request, generationSeconds: generationSeconds)
                        phase = .idle
                    case let .failed(code, message):
                        phase = .failed(message: message)
                        if code == "model_files_damaged" {
                            modelManager.markDamaged(modelId: request.modelId, message: message)
                        }
                    }
                }
            } catch {
                phase = .failed(message: error.localizedDescription)
            }
        }
    }

    func cancel() {
        guard let activeRequestId else { return }
        activeTask?.cancel()
        Task { try? await client.cancel(requestId: activeRequestId) }
        phase = .idle
    }

    func dismissMemoryWarning() {
        pendingMemoryWarning = nil
    }

    func proceedDespiteMemoryWarning() {
        pendingMemoryWarning = nil
        submit(forceIgnoreMemoryWarning: true)
    }

    private func persist(images: [BackendEvent.ImageResult], request: GenerationRequest, generationSeconds: Double) {
        let batchId = UUID()
        var newEntries: [HistoryEntry] = []
        for image in images {
            let sourceURL = URL(fileURLWithPath: image.path)
            let entry = HistoryEntry(
                id: UUID(),
                batchId: batchId,
                createdAt: Date(),
                modelId: request.modelId,
                modelDisplayName: modelManager.selectedModel?.displayName ?? request.modelId,
                prompt: request.prompt,
                negativePrompt: request.negativePrompt,
                parameters: request.parameters,
                seedUsed: image.seed,
                imageFilename: sourceURL.lastPathComponent,
                generationSeconds: generationSeconds,
                sourceImageFilename: request.sourceImagePath.map { URL(fileURLWithPath: $0).lastPathComponent }
            )
            if let saved = try? historyStore.record(entry, sourceImageURL: sourceURL) {
                newEntries.append(saved)
            }
        }
        lastCompletedEntries = newEntries
    }
}
