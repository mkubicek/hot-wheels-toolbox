// Builds a 3D model from photos with Apple's Object Capture (RealityKit) and writes down where each photo was taken.
//
// needs:  a Mac with Apple silicon, macOS 14 or newer, the Xcode command line tools
// build:  swiftc -O -parse-as-library recon.swift -o recon
// run:    ./recon <photo folder> <output folder> <detail>[,<detail>...] [cut-out]
//         detail = preview, reduced, medium, full or raw
//         cut-out = let Object Capture remove table and room by itself. Good for solid objects.
//                   We left it off, because our toy is made of thin bars.
// gives:  <output folder>/<detail>/    the model as .obj with its texture
//         <output folder>/poses.json   photo name -> position x, y, z and rotation as quaternion x, y, z, w
// time:   60 pretend photos of 3 megapixels took 3 to 4 minutes with "reduced" on a busy M3 Max. "full" takes longer.
//
// Everything runs on this computer. Nothing is sent anywhere.

import Foundation
import RealityKit

let usage = "usage: recon <photo folder> <output folder> <preview|reduced|medium|full|raw>[,...] [cut-out]"

let detailNames: [String: PhotogrammetrySession.Request.Detail] = [
    "preview": .preview, "reduced": .reduced, "medium": .medium, "full": .full, "raw": .raw,
]

@main struct Recon {
    static func main() async throws {
        let arguments = CommandLine.arguments
        guard arguments.count >= 4 else {
            print(usage)
            exit(2)
        }
        let wanted = arguments[3].split(separator: ",").map(String.init)
        guard wanted.allSatisfy({ detailNames[$0] != nil }) else {
            print(usage)
            exit(2)
        }
        let photos = URL(fileURLWithPath: arguments[1], isDirectory: true)
        let output = URL(fileURLWithPath: arguments[2], isDirectory: true)

        var settings = PhotogrammetrySession.Configuration()
        settings.isObjectMaskingEnabled = arguments.dropFirst(4).contains("cut-out")
        settings.featureSensitivity = .high
        settings.sampleOrdering = .unordered

        var requests: [PhotogrammetrySession.Request] = [.poses, .bounds]
        for name in wanted {
            let folder = output.appendingPathComponent(name, isDirectory: true)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            requests.append(.modelFile(url: folder, detail: detailNames[name]!))
        }

        let session = try PhotogrammetrySession(input: photos, configuration: settings)
        let listener = Task { try await report(session, output) }
        try session.process(requests: requests)
        try await listener.value
    }

    /// Prints what the session is doing and saves the camera positions when they arrive.
    static func report(_ session: PhotogrammetrySession, _ output: URL) async throws {
        let start = Date()
        func seconds() -> String { String(format: "%.0fs", Date().timeIntervalSince(start)) }
        var lastStep = -1

        for try await message in session.outputs {
            switch message {
            case .inputComplete:
                print("photos read", seconds())
            case .requestProgress(_, let fraction):
                let step = Int(fraction * 20)
                if step != lastStep {
                    lastStep = step
                    print("progress \(step * 5)%", seconds())
                }
            case .requestComplete(_, .modelFile(let url)):
                print("model", url.path, seconds())
            case .requestComplete(_, .poses(let poses)):
                print("photos placed", try save(poses, output), seconds())
            case .requestComplete(_, .bounds(let box)):
                print("box", box.min, box.max, seconds())
            case .requestError(let request, let error):
                print("ERROR", request, error)
            case .invalidSample(let number, let reason):
                print("photo cannot be read:", number, reason)
            case .skippedSample(let number):
                print("photo skipped:", number)
            case .automaticDownsampling:
                print("photos were made smaller to fit into memory")
            case .processingComplete:
                print("complete", seconds())
                fflush(stdout)
                return
            default:
                break
            }
            fflush(stdout)
        }
    }

    /// Writes poses.json and returns how many photos it holds.
    static func save(_ poses: PhotogrammetrySession.Poses, _ output: URL) throws -> Int {
        var table: [String: [Float]] = [:]
        for (sample, pose) in poses.posesBySample {
            guard let url = poses.urlsBySample[sample] else { continue }
            let place = pose.translation
            let turn = pose.rotation
            table[url.deletingPathExtension().lastPathComponent] = [
                place.x, place.y, place.z, turn.imag.x, turn.imag.y, turn.imag.z, turn.real,
            ]
        }
        try JSONEncoder().encode(table).write(to: output.appendingPathComponent("poses.json"))
        return table.count
    }
}
