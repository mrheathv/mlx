import AppKit
import SwiftUI
import UniformTypeIdentifiers

struct PromptFormView: View {
    @EnvironmentObject private var generationViewModel: GenerationViewModel
    @EnvironmentObject private var modelManager: ModelManager

    var body: some View {
        Form {
            Section {
                ModelPickerView()
            }

            if showsEditSection {
                editPhotoSection
            }

            Section("Prompt") {
                TextEditor(text: $generationViewModel.prompt)
                    .frame(minHeight: 90)
                    .overlay(alignment: .topLeading) {
                        if generationViewModel.prompt.isEmpty {
                            Text(generationViewModel.editPhotoURL == nil
                                 ? "Describe the image you want…"
                                 : "Describe the change, e.g. “make it a watercolor painting”…")
                                .foregroundStyle(.tertiary)
                                .padding(.top, 8)
                                .padding(.leading, 5)
                                .allowsHitTesting(false)
                        }
                    }
                if modelManager.selectedModel?.supportsNegativePrompt ?? false {
                    TextField("Negative prompt (optional)", text: $generationViewModel.negativePrompt)
                }
            }

            Section("Parameters") {
                Stepper(
                    "Steps: \(generationViewModel.parameters.steps)",
                    value: $generationViewModel.parameters.steps,
                    in: 1...(modelManager.selectedModel?.maxRecommendedSteps ?? 50)
                )

                if modelManager.selectedModel?.supportsGuidanceScale ?? true {
                    HStack {
                        Text("Guidance: \(generationViewModel.parameters.guidanceScale, specifier: "%.1f")")
                        Slider(value: $generationViewModel.parameters.guidanceScale, in: 0...15, step: 0.5)
                    }
                }

                Picker("Shape", selection: shapeBinding) {
                    ForEach(AspectRatioPreset.allCases) { preset in
                        Text(preset.rawValue).tag(preset)
                    }
                }

                VStack(alignment: .leading, spacing: 4) {
                    Picker("Size", selection: sizeBinding) {
                        ForEach(SizePreset.allCases) { size in
                            Text(size.rawValue).tag(size)
                        }
                    }
                    .pickerStyle(.segmented)
                    Text("\(generationViewModel.parameters.width) × \(generationViewModel.parameters.height) px")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }

                Stepper(
                    "Batch size: \(generationViewModel.parameters.batchSize)",
                    value: $generationViewModel.parameters.batchSize,
                    in: 1...8
                )

                HStack {
                    TextField("Seed", value: $generationViewModel.parameters.seed, format: .number)
                        .textFieldStyle(.roundedBorder)
                    Toggle("Lock", isOn: $generationViewModel.parameters.seedLocked)
                        .toggleStyle(.checkbox)
                    Button {
                        generationViewModel.parameters.seed = UInt32.random(in: 0...UInt32.max)
                    } label: {
                        Image(systemName: "shuffle")
                    }
                    .disabled(generationViewModel.parameters.seedLocked)
                    .help("Randomize seed")
                }
            }

            Section {
                if case let .failed(message) = generationViewModel.phase {
                    Label(message, systemImage: "exclamationmark.triangle.fill")
                        .foregroundStyle(.red)
                }
                HStack {
                    Button(isGenerating ? "Cancel" : "Generate") {
                        if isGenerating {
                            generationViewModel.cancel()
                        } else {
                            generationViewModel.submit()
                        }
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(!isGenerating && !generationViewModel.canSubmit)
                }
            }
        }
        .formStyle(.grouped)
        .dropDestination(for: URL.self) { urls, _ in
            guard let url = urls.first(where: \.isFileURL) else { return false }
            generationViewModel.setEditPhoto(from: url)
            return true
        }
    }

    private var showsEditSection: Bool {
        (modelManager.selectedModel?.supportsEditing ?? false) || generationViewModel.editPhotoURL != nil
    }

    private var editPhotoSection: some View {
        Section("Edit a photo") {
            if let photo = generationViewModel.editPhotoURL {
                HStack(alignment: .top, spacing: 12) {
                    AsyncImageFromDisk(url: photo)
                        .aspectRatio(contentMode: .fit)
                        .frame(maxWidth: 120, maxHeight: 120)
                        .clipShape(RoundedRectangle(cornerRadius: 6))
                    VStack(alignment: .leading, spacing: 8) {
                        Text("The prompt describes what to change. The output keeps the photo's shape.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                        HStack {
                            Button("Replace…") { chooseEditPhoto() }
                            Button("Remove", role: .destructive) { generationViewModel.clearEditPhoto() }
                        }
                    }
                }
                if generationViewModel.editPhotoNeedsEditingModel {
                    Label(
                        "\(modelManager.selectedModel?.displayName ?? "This model") can't edit photos. Pick a FLUX.2 [klein] model, or remove the photo.",
                        systemImage: "exclamationmark.triangle.fill"
                    )
                    .foregroundStyle(.orange)
                }
            } else {
                HStack {
                    Button("Choose Photo…") { chooseEditPhoto() }
                    Text("or drop an image here")
                        .foregroundStyle(.secondary)
                }
            }
            if let error = generationViewModel.editPhotoError {
                Label(error, systemImage: "exclamationmark.triangle.fill")
                    .foregroundStyle(.red)
            }
        }
    }

    private func chooseEditPhoto() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.image]
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        panel.message = "Choose a photo to edit"
        if panel.runModal() == .OK, let url = panel.url {
            generationViewModel.setEditPhoto(from: url)
        }
    }

    private var isGenerating: Bool {
        switch generationViewModel.phase {
        case .loadingModel, .generating, .finishing: return true
        default: return false
        }
    }

    /// Shape and size are both derived from the stored width/height, so
    /// reusing a past generation's settings shows the right selections.
    private var currentPreset: (AspectRatioPreset, SizePreset) {
        AspectRatioPreset.preset(
            width: generationViewModel.parameters.width,
            height: generationViewModel.parameters.height
        ) ?? (.square, .standard)
    }

    private func apply(_ aspect: AspectRatioPreset, _ size: SizePreset) {
        let dims = aspect.dimensions(size)
        generationViewModel.parameters.width = dims.width
        generationViewModel.parameters.height = dims.height
    }

    private var shapeBinding: Binding<AspectRatioPreset> {
        Binding(
            get: { currentPreset.0 },
            set: { apply($0, currentPreset.1) }
        )
    }

    private var sizeBinding: Binding<SizePreset> {
        Binding(
            get: { currentPreset.1 },
            set: { apply(currentPreset.0, $0) }
        )
    }
}
