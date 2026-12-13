// Leocherd Iris Energy — Automated Unity Editor Batchmode Round-Trip Verifier (Milestone 3)
// Place inside any Unity project's `Assets/Editor/` directory and execute via:
//   Unity.exe -batchmode -nographics -quit -projectPath <proj> \
//     -executeMethod IrisRoundTripVerifier.RunFromCli \
//     -irisFbxPath <path/to/studio_athletic_runner.fbx> \
//     -irisReportPath <path/to/unity_roundtrip_report.json>

#if UNITY_EDITOR
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;

public static class IrisRoundTripVerifier
{
    [Serializable]
    private class MaterialRecord
    {
        public string materialName;
        public string shaderName;
        public string mainTextureName;
        public int mainTextureWidth;
        public int mainTextureHeight;
    }

    [Serializable]
    private class SampledDeformationRecord
    {
        public string label;
        public float timeSec;
        public int vertexCount;
        public float maxVertexDisplacementFromRest;
        public float boundsSizeX;
        public float boundsSizeY;
        public float boundsSizeZ;
        public bool hasNaN;
    }

    [Serializable]
    private class UnityRoundTripReport
    {
        public string engine;
        public string unityVersion;
        public string sourceFbxPath;
        public string animationType;
        public string status;
        public List<string> failures = new List<string>();
        public int boneCount;
        public List<string> boneNames = new List<string>();
        public string clipName;
        public float clipFrameRate;
        public float clipLengthSec;
        public int curveBindingCount;
        public bool hasRootMotionCurves;
        public List<MaterialRecord> materials = new List<MaterialRecord>();
        public List<SampledDeformationRecord> deformationSamples = new List<SampledDeformationRecord>();
    }

    private static string GetArg(string name, string fallback = "")
    {
        string[] args = Environment.GetCommandLineArgs();
        for (int i = 0; i < args.Length - 1; i++)
        {
            if (string.Equals(args[i], name, StringComparison.OrdinalIgnoreCase))
            {
                return args[i + 1];
            }
        }
        return fallback;
    }

    public static void RunFromCli()
    {
        string fbxSrc = GetArg("-irisFbxPath");
        string reportPath = GetArg("-irisReportPath", Path.Combine(Application.dataPath, "..", "unity_roundtrip_report.json"));
        string rigMode = GetArg("-irisRigMode", "Generic");
        int minBones = 12;
        int.TryParse(GetArg("-irisMinBones", "12"), out minBones);

        var report = new UnityRoundTripReport
        {
            engine = "Unity",
            unityVersion = Application.unityVersion,
            sourceFbxPath = fbxSrc,
            animationType = rigMode,
            status = "FAILED",
        };

        try
        {
            if (string.IsNullOrEmpty(fbxSrc) || !File.Exists(fbxSrc))
            {
                report.failures.Add("FBX file not found: " + fbxSrc);
                WriteReport(report, reportPath);
                EditorApplication.Exit(1);
                return;
            }

            // Anchor physical disk I/O to Application.dataPath so CWD differences in -batchmode never misplace files,
            // while keeping "Assets/..." project-relative paths for AssetDatabase APIs.
            string diskImportDir = Path.Combine(Application.dataPath, "IrisRoundTrip");
            string diskTexDir = Path.Combine(diskImportDir, "Textures");
            Directory.CreateDirectory(diskImportDir);
            Directory.CreateDirectory(diskTexDir);

            string assetFileName = Path.GetFileName(fbxSrc);
            string diskAssetPath = Path.Combine(diskImportDir, assetFileName);
            string assetPath = "Assets/IrisRoundTrip/" + assetFileName;
            string texAssetFolder = "Assets/IrisRoundTrip/Textures";

            File.Copy(fbxSrc, diskAssetPath, true);
            AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);

            var importer = AssetImporter.GetAtPath(assetPath) as ModelImporter;
            if (importer == null)
            {
                report.failures.Add("AssetImporter is not a ModelImporter for: " + assetPath);
                WriteReport(report, reportPath);
                EditorApplication.Exit(1);
                return;
            }

            // Explicit documented Unity import settings
            importer.globalScale = 1.0f;
            importer.useFileScale = true;
            importer.importAnimation = true;
            importer.materialImportMode = ModelImporterMaterialImportMode.ImportStandard;
            importer.materialLocation = ModelImporterMaterialLocation.InPrefab;
            importer.animationType = string.Equals(rigMode, "Humanoid", StringComparison.OrdinalIgnoreCase)
                ? ModelImporterAnimationType.Human
                : ModelImporterAnimationType.Generic;
            importer.ExtractTextures(texAssetFolder);
            AssetDatabase.WriteImportSettingsIfDirty(assetPath);
            AssetDatabase.ImportAsset(assetPath, ImportAssetOptions.ForceUpdate | ImportAssetOptions.ForceSynchronousImport);
            AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);

            GameObject prefab = AssetDatabase.LoadAssetAtPath<GameObject>(assetPath);
            if (prefab == null)
            {
                report.failures.Add("Failed to load imported GameObject prefab.");
                WriteReport(report, reportPath);
                EditorApplication.Exit(1);
                return;
            }

            GameObject instance = UnityEngine.Object.Instantiate(prefab);
            var smr = instance.GetComponentInChildren<SkinnedMeshRenderer>();
            if (smr == null)
            {
                report.failures.Add("No SkinnedMeshRenderer found in imported FBX.");
            }
            else
            {
                report.boneCount = smr.bones != null ? smr.bones.Length : 0;
                if (smr.bones != null)
                {
                    report.boneNames = smr.bones.Select(b => b != null ? b.name : "<null>").ToList();
                }
                if (report.boneCount < minBones)
                {
                    report.failures.Add($"Expected >= {minBones} bones, found {report.boneCount}");
                }

                // Materials & embedded/extracted textures
                foreach (var mat in smr.sharedMaterials)
                {
                    if (mat == null) continue;
                    Texture tex = mat.HasProperty("_BaseMap") ? mat.GetTexture("_BaseMap") : mat.mainTexture;
                    if (tex == null) tex = mat.mainTexture;
                    report.materials.Add(new MaterialRecord
                    {
                        materialName = mat.name,
                        shaderName = mat.shader != null ? mat.shader.name : "<null>",
                        mainTextureName = tex != null ? tex.name : "",
                        mainTextureWidth = tex != null ? tex.width : 0,
                        mainTextureHeight = tex != null ? tex.height : 0,
                    });
                }
                if (!report.materials.Any(m => m.mainTextureWidth >= 256 && m.mainTextureHeight >= 256))
                {
                    report.failures.Add("No embedded/extracted diffuse texture (>=256x256) bound to material.");
                }
            }

            // Animation clip verification
            var clips = AssetDatabase.LoadAllAssetsAtPath(assetPath)
                .OfType<AnimationClip>()
                .Where(c => !c.name.StartsWith("__preview__"))
                .ToArray();

            if (clips.Length == 0)
            {
                report.failures.Add("No AnimationClip imported from FBX.");
            }
            else
            {
                AnimationClip clip = clips[0];
                var bindings = AnimationUtility.GetCurveBindings(clip);
                report.clipName = clip.name;
                report.clipFrameRate = clip.frameRate;
                report.clipLengthSec = clip.length;
                report.curveBindingCount = bindings.Length;
                string[] rootTokens = new[] { "Hips", "Pelvis", "Vertebra_0", "Thorax", "Body_Core", "CentralBody" };
                report.hasRootMotionCurves = bindings.Any(b =>
                    rootTokens.Any(tok => b.path.Contains(tok)) || b.propertyName.Contains("m_LocalPosition"));

                if (clip.length <= 0.1f)
                {
                    report.failures.Add($"Animation clip duration too short ({clip.length:F3}s).");
                }

                // Sample skinned mesh deformation at Early / Middle / Late timestamps
                if (smr != null)
                {
                    Mesh restMesh = new Mesh();
                    smr.BakeMesh(restMesh);
                    Vector3[] restVerts = restMesh.vertices;

                    var sampleTimes = new (string label, float t)[]
                    {
                        ("early", 0.0f),
                        ("middle", clip.length * 0.5f),
                        ("late", clip.length),
                    };
                    foreach (var st in sampleTimes)
                    {
                        clip.SampleAnimation(instance, st.t);
                        Mesh baked = new Mesh();
                        smr.BakeMesh(baked);
                        Vector3[] verts = baked.vertices;
                        float maxDisp = 0.0f;
                        bool hasNaN = false;
                        int count = Mathf.Min(verts.Length, restVerts.Length);
                        for (int i = 0; i < count; i++)
                        {
                            Vector3 v = verts[i];
                            if (float.IsNaN(v.x) || float.IsNaN(v.y) || float.IsNaN(v.z))
                            {
                                hasNaN = true;
                                break;
                            }
                            float d = Vector3.Distance(v, restVerts[i]);
                            if (d > maxDisp) maxDisp = d;
                        }
                        report.deformationSamples.Add(new SampledDeformationRecord
                        {
                            label = st.label,
                            timeSec = st.t,
                            vertexCount = verts.Length,
                            maxVertexDisplacementFromRest = maxDisp,
                            boundsSizeX = baked.bounds.size.x,
                            boundsSizeY = baked.bounds.size.y,
                            boundsSizeZ = baked.bounds.size.z,
                            hasNaN = hasNaN,
                        });
                        if (hasNaN) report.failures.Add($"NaN vertices detected at {st.label} ({st.t:F2}s).");
                        UnityEngine.Object.DestroyImmediate(baked);
                    }
                    UnityEngine.Object.DestroyImmediate(restMesh);
                }
            }

            UnityEngine.Object.DestroyImmediate(instance);
            report.status = report.failures.Count == 0 ? "PASSED" : "FAILED";
        }
        catch (Exception ex)
        {
            report.failures.Add("Unhandled exception: " + ex.ToString());
            report.status = "FAILED";
        }

        WriteReport(report, reportPath);
        EditorApplication.Exit(report.status == "PASSED" ? 0 : 1);
    }

    private static void WriteReport(UnityRoundTripReport report, string path)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path)));
        File.WriteAllText(path, JsonUtility.ToJson(report, true));
        Debug.Log("[IrisRoundTripVerifier] Wrote report to " + path + " -> " + report.status);
    }
}
#endif
