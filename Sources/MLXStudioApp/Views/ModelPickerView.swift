import SwiftUI

struct ModelPickerView: View {
    @EnvironmentObject private var modelManager: ModelManager
    @EnvironmentObject private var generationViewModel: GenerationViewModel

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Picker("Model", selection: selectionBinding) {
                ForEach(modelManager.catalog) { model in
                    Text(model.displayName).tag(Optional(model.id))
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()

            if let model = modelManager.selectedModel {
                statusRow(for: model)
            }
        }
    }

    private var selectionBinding: Binding<String?> {
        Binding(
            get: { modelManager.selectedModelId },
            set: { newValue in
                modelManager.selectedModelId = newValue
                generationViewModel.onModelSelected()
            }
        )
    }

    @ViewBuilder
    private func statusRow(for model: ModelDescriptor) -> some View {
        switch modelManager.downloadStates[model.id] ?? .notDownloaded {
        case .notDownloaded:
            HStack {
                Label("Not downloaded (~\(String(format: "%.1f", model.approxDownloadGB)) GB)", systemImage: "arrow.down.circle")
                    .foregroundStyle(.secondary)
                Spacer()
                Button("Download") {
                    Task { await modelManager.ensureDownloaded(model) }
                }
            }
            .font(.callout)
        case let .downloading(fraction, note):
            VStack(alignment: .leading, spacing: 2) {
                ProgressView(value: fraction)
                Text(note ?? "Downloading… \(Int(fraction * 100))%")
                    .font(.caption)
                    .foregroundStyle(note == nil ? Color.secondary : Color.orange)
            }
        case .ready:
            Label("Ready", systemImage: "checkmark.circle.fill")
                .font(.callout)
                .foregroundStyle(.green)
        case let .failed(message):
            problemRow(message: message, color: .red, buttonTitle: "Try Again", model: model)
        case let .damaged(message):
            problemRow(message: message, color: .orange, buttonTitle: "Re-download", model: model)
        }
    }

    /// Download failures and damaged files both resume the download, which
    /// keeps every file already present and correct.
    private func problemRow(message: String, color: Color, buttonTitle: String, model: ModelDescriptor) -> some View {
        HStack(alignment: .top) {
            Label(message, systemImage: "exclamationmark.triangle.fill")
                .font(.callout)
                .foregroundStyle(color)
                .lineLimit(3)
                .textSelection(.enabled)
            Spacer()
            Button(buttonTitle) {
                Task { await modelManager.ensureDownloaded(model) }
            }
        }
    }
}
