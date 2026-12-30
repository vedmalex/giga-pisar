// z-infer STT backend: C-ABI (libz_infer.dylib) + HTTP (z-infer serve).
// Allows switching between all z-infer STT models (GigaAM v4, Qwen3-ASR,
// Cohere Transcribe 2.0, Whisper) and keeping the model resident in memory.

import Foundation

enum SttBackend: String, CaseIterable {
    case zInferCabi = "z_infer_cabi"
    case zInferHttp = "z_infer_http"
    case onnxLegacy = "onnx_legacy"

    var title: String {
        switch self {
        case .zInferCabi: return "z-infer (C-ABI)"
        case .zInferHttp: return "z-infer (HTTP)"
        case .onnxLegacy: return "ONNX (GigaAM)"
        }
    }

    static var current: SttBackend {
        get {
            if let raw = UserDefaults.standard.string(forKey: "sttBackend"),
               let val = SttBackend(rawValue: raw) {
                return val
            }
            return .zInferCabi
        }
        set { UserDefaults.standard.set(newValue.rawValue, forKey: "sttBackend") }
    }
}

struct ZInferModelEntry: Equatable, Identifiable {
    let id: String      // filename
    let path: String    // full path
    let title: String   // display name
}

enum ZInferSettings {
    static let defaultModelsDir: String = {
        let candidates = [
            NSHomeDirectory() + "/.cache/z-infer/models",
            "/Users/vedmalex/work/z-infer/models",
            NSHomeDirectory() + "/.giga/models",
            NSHomeDirectory() + "/.cache/z-infer",
        ]
        for c in candidates where FileManager.default.fileExists(atPath: c) {
            return c
        }
        return candidates[0]
    }()

    static var modelsDir: String {
        get {
            let v = UserDefaults.standard.string(forKey: "zInferModelsDir") ?? ""
            return v.isEmpty ? defaultModelsDir : v
        }
        set { UserDefaults.standard.set(newValue, forKey: "zInferModelsDir") }
    }

    static var selectedModel: String {
        get { UserDefaults.standard.string(forKey: "zInferModel") ?? "" }
        set { UserDefaults.standard.set(newValue, forKey: "zInferModel") }
    }

    static var httpUrl: String {
        get {
            let v = UserDefaults.standard.string(forKey: "zInferHttpUrl") ?? ""
            return v.isEmpty ? "http://127.0.0.1:8093" : v
        }
        set { UserDefaults.standard.set(newValue, forKey: "zInferHttpUrl") }
    }

    static var httpModel: String {
        get { UserDefaults.standard.string(forKey: "zInferHttpModel") ?? "" }
        set { UserDefaults.standard.set(newValue, forKey: "zInferHttpModel") }
    }

    static var language: String {
        get {
            let v = UserDefaults.standard.string(forKey: "zInferLang") ?? ""
            return v.isEmpty ? "ru" : v
        }
        set { UserDefaults.standard.set(newValue, forKey: "zInferLang") }
    }

    /// Scans `dir` (and 1 level of subdirectories) for STT model files (.gguf / .bin).
    static func availableLocalModels(in dir: String = modelsDir) -> [ZInferModelEntry] {
        let fm = FileManager.default
        guard let items = try? fm.contentsOfDirectory(atPath: dir) else { return [] }
        var found: [ZInferModelEntry] = []

        func inspect(_ fullPath: String, _ name: String) {
            let lower = name.lowercased()
            let isGguf = lower.hasSuffix(".gguf")
            let isBin = lower.hasSuffix(".bin")
            let isTzf = lower.hasSuffix(".tzf")
            guard isGguf || isBin || isTzf else { return }
            // Skip non-STT models (VAD, diarization, TTS, embeddings, LLM)
            for skip in ["silero", "vad", "diar", "tts", "embed", "rerank", "bge", "e5", "nomic", "gemma", "llama", "phoneme", "voxcpm"] {
                if lower.contains(skip) { return }
            }
            // Keep known STT families (gigaam, qwen3-asr / asr, cohere, whisper, tinyasr .tzf)
            let isStt = isTzf || lower.contains("gigaam") || lower.contains("asr") || lower.contains("cohere") || lower.contains("whisper")
            guard isStt else { return }
            let title = displayTitle(for: name)
            found.append(ZInferModelEntry(id: name, path: fullPath, title: title))
        }

        for item in items {
            let full = (dir as NSString).appendingPathComponent(item)
            var isDir: ObjCBool = false
            if fm.fileExists(atPath: full, isDirectory: &isDir), isDir.boolValue {
                if let sub = try? fm.contentsOfDirectory(atPath: full) {
                    for s in sub {
                        inspect((full as NSString).appendingPathComponent(s), s)
                    }
                }
            } else {
                inspect(full, item)
            }
        }

        // Deterministic sort: GigaAM first, then Qwen3-ASR, Cohere, Whisper, alphabetical
        func rank(_ name: String) -> Int {
            let l = name.lowercased()
            if l.contains("gigaam") { return 0 }
            if l.contains("qwen") || l.contains("asr") { return 1 }
            if l.contains("cohere") { return 2 }
            if l.contains("whisper") { return 3 }
            return 4
        }
        return found.sorted { a, b in
            let ra = rank(a.id), rb = rank(b.id)
            return ra != rb ? ra < rb : a.id < b.id
        }
    }

    static func displayTitle(for filename: String) -> String {
        (filename as NSString).deletingPathExtension
    }

    static func cleanAsrText(_ raw: String) -> String {
        if let range = raw.range(of: "<asr_text>") {
            return String(raw[range.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return raw.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    static var hasReadyModel: Bool {
        switch SttBackend.current {
        case .zInferCabi: return resolvedLocalModel() != nil
        case .zInferHttp: return !httpUrl.trimmingCharacters(in: .whitespaces).isEmpty
        case .onnxLegacy: return false
        }
    }

    static func resolvedLocalModel(in dir: String = modelsDir) -> ZInferModelEntry? {
        let all = availableLocalModels(in: dir)
        if !selectedModel.isEmpty, let match = all.first(where: { $0.id == selectedModel || $0.path == selectedModel }) {
            return match
        }
        return all.first
    }

    /// Fetches available STT model IDs from `z-infer serve` (`GET /v1/models`).
    static func fetchHttpModels(baseUrl: String = httpUrl) -> [String] {
        let trimmed = baseUrl.trimmingCharacters(in: CharacterSet(charactersIn: "/ "))
        guard let url = URL(string: "\(trimmed)/v1/models") else { return [] }
        var req = URLRequest(url: url, timeoutInterval: 2.5)
        req.httpMethod = "GET"
        let sem = DispatchSemaphore(value: 0)
        var result: [String] = []
        URLSession.shared.dataTask(with: req) { data, _, _ in
            defer { sem.signal() }
            guard let data,
                  let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return }
            let list = (obj["data"] as? [[String: Any]]) ?? (obj["models"] as? [[String: Any]]) ?? []
            for item in list {
                if let kind = item["kind"] as? String, kind != "stt" { continue }
                if let id = item["id"] as? String, !id.isEmpty { result.append(id) }
            }
        }.resume()
        _ = sem.wait(timeout: .now() + 3.0)
        return result
    }
}

enum ZInferError: LocalizedError {
    case failed(String)
    var errorDescription: String? {
        switch self { case .failed(let s): return s }
    }
}

/// Native C-ABI wrapper around `libz_infer.dylib` (GGUF/GGML) and `libztb_inferer.dylib` (TinyASR .tzf, Blood + Metal GPU).
final class ZInferCabiEngine {
    private let zHandle: OpaquePointer?
    private let ztbHandle: UInt64
    let arch: String
    let modelPath: String

    init(modelPath: String, threads: UInt32 = 0) throws {
        self.modelPath = modelPath
        if modelPath.lowercased().hasSuffix(".tzf") {
            let h: UInt64 = modelPath.utf8CString.withUnsafeBufferPointer { buf in
                let n = max(0, buf.count - 1)
                return buf.baseAddress!.withMemoryRebound(to: UInt8.self, capacity: n) { ptr in
                    ztb_stt_open(ptr, n, threads)
                }
            }
            guard h != 0 else {
                throw ZInferError.failed("ztb_stt_open failed for \(modelPath)")
            }
            self.zHandle = nil
            self.ztbHandle = h
            self.arch = "tinyasr (Blood+Metal)"
            return
        }

        var errPtr: UnsafeMutablePointer<CChar>? = nil
        guard let h = modelPath.withCString({ cPath in
            z_infer_stt_open(cPath, threads, &errPtr)
        }) else {
            let msg = errPtr.map { String(cString: $0) } ?? "z_infer_stt_open failed"
            if let e = errPtr { z_infer_string_free(e) }
            throw ZInferError.failed(msg)
        }
        if let e = errPtr { z_infer_string_free(e) }
        self.zHandle = h
        self.ztbHandle = 0
        if let cArch = z_infer_stt_model_arch(h) {
            self.arch = String(cString: cArch)
        } else {
            self.arch = "unknown"
        }
    }

    deinit {
        if ztbHandle != 0 {
            ztb_stt_close(ztbHandle)
        }
        if let h = zHandle {
            z_infer_stt_close(h)
        }
    }

    func transcribe(samples: [Float], rate: Int, lang: String?) throws -> String {
        guard rate == 16000 else {
            throw ZInferError.failed("z-infer requires 16000 Hz audio, got \(rate)")
        }
        if samples.isEmpty { return "" }

        if ztbHandle != 0 {
            let langStr = (lang?.isEmpty == false) ? lang! : "ru"
            var outBuf = [UInt8](repeating: 0, count: 65536)
            let rc: Int32 = samples.withUnsafeBufferPointer { pcm in
                langStr.utf8CString.withUnsafeBufferPointer { lbuf in
                    let lLen = max(0, lbuf.count - 1)
                    return lbuf.baseAddress!.withMemoryRebound(to: UInt8.self, capacity: lLen) { lptr in
                        outBuf.withUnsafeMutableBufferPointer { obuf in
                            ztb_stt_transcribe_f32(ztbHandle, pcm.baseAddress, pcm.count, lptr, lLen, obuf.baseAddress, obuf.count)
                        }
                    }
                }
            }
            if rc < 0 {
                throw ZInferError.failed("ztb_stt_transcribe_f32 error \(rc)")
            }
            let text = String(bytes: outBuf.prefix(Int(rc)), encoding: .utf8) ?? ""
            return ZInferSettings.cleanAsrText(text)
        }

        guard let handle = zHandle else {
            throw ZInferError.failed("z-infer handle is nil")
        }
        var textPtr: UnsafeMutablePointer<CChar>? = nil
        var errPtr: UnsafeMutablePointer<CChar>? = nil
        let rc: Int32 = samples.withUnsafeBufferPointer { buf in
            if let lang, !lang.isEmpty {
                return lang.withCString { cLang in
                    z_infer_stt_transcribe_f32(handle, buf.baseAddress, buf.count, cLang, &textPtr, &errPtr)
                }
            } else {
                return z_infer_stt_transcribe_f32(handle, buf.baseAddress, buf.count, nil, &textPtr, &errPtr)
            }
        }
        defer {
            if let t = textPtr { z_infer_string_free(t) }
            if let e = errPtr { z_infer_string_free(e) }
        }
        if rc != 0 {
            let msg = errPtr.map { String(cString: $0) } ?? "z_infer_stt_transcribe_f32 error \(rc)"
            throw ZInferError.failed(msg)
        }
        return ZInferSettings.cleanAsrText(textPtr.map { String(cString: $0) } ?? "")
    }
}

/// HTTP client for `z-infer serve` (`POST /v1/audio/transcriptions`).
final class ZInferHttpEngine {
    let baseUrl: String
    let model: String?
    let lang: String?

    init(baseUrl: String, model: String?, lang: String?) {
        self.baseUrl = baseUrl.trimmingCharacters(in: CharacterSet(charactersIn: "/ "))
        self.model = (model?.isEmpty == false) ? model : nil
        self.lang = (lang?.isEmpty == false) ? lang : nil
    }

    func transcribe(samples: [Float], rate: Int) throws -> String {
        guard let url = URL(string: "\(baseUrl)/v1/audio/transcriptions") else {
            throw ZInferError.failed("Invalid z-infer HTTP URL: \(baseUrl)")
        }
        let wav = Self.makeWavData(samples: samples, sampleRate: rate)
        let boundary = "ZInferBoundary-\(UUID().uuidString)"
        var body = Data()

        func appendField(_ name: String, _ value: String) {
            body.append("--\(boundary)\r\n".data(using: .utf8)!)
            body.append("Content-Disposition: form-data; name=\"\(name)\"\r\n\r\n".data(using: .utf8)!)
            body.append("\(value)\r\n".data(using: .utf8)!)
        }

        if let model { appendField("model", model) }
        if let lang { appendField("language", lang) }

        body.append("--\(boundary)\r\n".data(using: .utf8)!)
        body.append("Content-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\n".data(using: .utf8)!)
        body.append("Content-Type: audio/wav\r\n\r\n".data(using: .utf8)!)
        body.append(wav)
        body.append("\r\n--\(boundary)--\r\n".data(using: .utf8)!)

        var req = URLRequest(url: url, timeoutInterval: 60)
        req.httpMethod = "POST"
        req.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
        req.httpBody = body

        let sem = DispatchSemaphore(value: 0)
        var respData: Data?
        var respErr: Error?
        var statusCode = 0

        URLSession.shared.dataTask(with: req) { data, resp, err in
            respData = data
            respErr = err
            statusCode = (resp as? HTTPURLResponse)?.statusCode ?? 0
            sem.signal()
        }.resume()
        _ = sem.wait(timeout: .now() + 65)

        if let respErr { throw ZInferError.failed("HTTP error: \(respErr.localizedDescription)") }
        guard statusCode == 200, let data = respData else {
            let msg = respData.flatMap { String(data: $0, encoding: .utf8) } ?? "HTTP \(statusCode)"
            throw ZInferError.failed("z-infer serve returned \(statusCode): \(msg)")
        }
        guard let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let text = json["text"] as? String else {
            throw ZInferError.failed("Invalid JSON response from z-infer serve")
        }
        return ZInferSettings.cleanAsrText(text)
    }

    private static func makeWavData(samples: [Float], sampleRate: Int) -> Data {
        let numSamples = samples.count
        let dataSize = UInt32(numSamples * 2)
        var out = Data(capacity: 44 + Int(dataSize))

        func appendU32(_ v: UInt32) {
            var le = v.littleEndian
            out.append(Data(bytes: &le, count: 4))
        }
        func appendU16(_ v: UInt16) {
            var le = v.littleEndian
            out.append(Data(bytes: &le, count: 2))
        }

        out.append("RIFF".data(using: .ascii)!)
        appendU32(36 + dataSize)
        out.append("WAVE".data(using: .ascii)!)
        out.append("fmt ".data(using: .ascii)!)
        appendU32(16)
        appendU16(1) // PCM
        appendU16(1) // mono
        appendU32(UInt32(sampleRate))
        appendU32(UInt32(sampleRate * 2))
        appendU16(2)
        appendU16(16)
        out.append("data".data(using: .ascii)!)
        appendU32(dataSize)

        for s in samples {
            let clamped = max(-1.0, min(1.0, s))
            var i16 = Int16(clamped * 32767.0).littleEndian
            out.append(Data(bytes: &i16, count: 2))
        }
        return out
    }
}
