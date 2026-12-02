// 대리 세계 + A·B 3DGS 겹쳐 렌더 (계획 v3.7 12/04 M1 — "A PLY 를 같은 Unity 프로젝트에 띄워 대리 세계 이음새와 겹쳐 본다").
//
// 설정 json (코드/스플랫_겹침.py 가 만든다) 을 -overlayConfig <경로> 로 받는다:
//   splats  [{name, path(PLY 절대 경로), m(4×4 행 우선 — nerfstudio 정규화 좌표 → Unity, 거울 포함)}]
//   shots   [{name, pos, fwd, up (Unity), vfov}]
// 샷마다 세 장: <name>_proxy.png (대리 세계 분할색만), <name>_splat.png (스플랫만, 검은 배경), <name>_both.png (둘 다).
// 장면은 마지막 BuildAndRender 가 저장한 Assets/Scenes/ProxyWorld.unity 를 연다 (사양과 같은 세계).
//
// 🔴 aras-p UnityGaussianSplatting v2 는 D3D12/Vulkan 에서만 돈다 → 배치 모드에 -force-d3d12.
//    불러오기는 비동기(EditorApplication.update)라 배치 메서드 안에서는 UpdateLoading 을 직접 돌린다.
//    거울 변환(사양 오른손 → Unity 왼손)은 GameObject 의 음수 스케일 (−s, s, s) 로 건다.
//
// 실행:
//   Unity.exe -batchmode -force-d3d12 -projectPath unity/ProxyWorld -executeMethod SplatOverlay.Render
//             -overlayConfig <json> -quit -logFile unity/overlay.log
using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using GaussianSplatting.Runtime;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class SplatOverlay
{
    [Serializable] class Splat_ { public string name, path; public float[] m; }
    // sky_w (12/03): sky_blend 이면 이 샷의 신경 하늘 w (A 의 몫) — 스플랫 샷 배경을 SkyBlend 하늘 상자로
    [Serializable] class Shot_ { public string name; public float[] pos, fwd, up; public float vfov; public float sky_w; }
    // modes: 찍을 것 (splat / both / proxy). 비어 있으면 셋 다. 워크스루는 splat 만.
    [Serializable] class Cfg_ { public string out_dir; public int width, height; public float[] sky; public Splat_[] splats; public Shot_[] shots; public string[] modes; public bool sky_blend; }

    static string Arg(string key)
    {
        var a = Environment.GetCommandLineArgs();
        for (int i = 0; i < a.Length - 1; i++) if (a[i] == key) return a[i + 1];
        throw new Exception($"{key} 인자가 없다");
    }

    static Vector3 V(float[] v) => new Vector3(v[0], v[1], v[2]);

    // 4×4 (행 우선) = s·Q·diag(−1,1,1) 로 보고 transform 에 건다 (Q 는 고유 회전)
    static void SetTransform(Transform t, float[] m)
    {
        var c0 = new Vector3(m[0], m[4], m[8]);
        var c1 = new Vector3(m[1], m[5], m[9]);
        var c2 = new Vector3(m[2], m[6], m[10]);
        float s = c1.magnitude;
        float det = Vector3.Dot(Vector3.Cross(c0, c1), c2);
        float sx = det < 0 ? -s : s;
        // Q 의 열 = (c0/sx, c1/s, c2/s)
        var q1 = c1 / s;
        var q2 = c2 / s;
        t.SetPositionAndRotation(new Vector3(m[3], m[7], m[11]), Quaternion.LookRotation(q2, q1));
        t.localScale = new Vector3(sx, s, s);
        var back = t.localToWorldMatrix;
        float err = 0;
        for (int r = 0; r < 3; r++) for (int c = 0; c < 4; c++) err = Mathf.Max(err, Mathf.Abs(back[r, c] - m[r * 4 + c]));
        if (err > 1e-3f * Mathf.Max(1, s)) throw new Exception($"{t.name}: 변환 분해 오차 {err}");
    }

    public static void Render()
    {
        var cfg = JsonUtility.FromJson<Cfg_>(File.ReadAllText(Arg("-overlayConfig")));
        Directory.CreateDirectory(cfg.out_dir);
        Debug.Log($"[SplatOverlay] 그래픽 API {SystemInfo.graphicsDeviceType}, 컴퓨트 {SystemInfo.supportsComputeShaders}");
        EditorSceneManager.OpenScene("Assets/Scenes/ProxyWorld.unity", OpenSceneMode.Single);
        var proxy = GameObject.Find("ProxyWorld");
        if (proxy == null) throw new Exception("ProxyWorld 가 장면에 없다 — 먼저 Proxy/Build And Render");

        var opt = new GameObject("SplatOptions").AddComponent<GaussianSplatRenderingOptions>();
        opt.m_Transparency = TransparencyMode.SortedBlended;     // 정적 렌더 — 시간 누적 필터 없이

        var update = typeof(GaussianSplatRenderer).GetMethod("UpdateLoading", BindingFlags.NonPublic | BindingFlags.Instance);
        var rs = new List<GaussianSplatRenderer>();
        foreach (var sp in cfg.splats)
        {
            var go = new GameObject(sp.name);
            SetTransform(go.transform, sp.m);
            var r = go.AddComponent<GaussianSplatRenderer>();
            r.m_SourcePath = sp.path;
            r.Reload();
            var t0 = DateTime.Now;
            while (r.isLoading && (DateTime.Now - t0).TotalSeconds < 600) update.Invoke(r, null);
            if (r.loadError != null || r.splatCount == 0) throw new Exception($"{sp.name}: 불러오기 실패 {r.loadError} (splats {r.splatCount})");
            Debug.Log($"[SplatOverlay] {sp.name}: {r.splatCount} splats, {(DateTime.Now - t0).TotalSeconds:F1}s, 위치 {go.transform.position}, 스케일 {go.transform.localScale}");
            rs.Add(r);
        }

        int W = cfg.width, H = cfg.height;
        var cam = new GameObject("OverlayCam").AddComponent<Camera>();
        cam.nearClipPlane = 0.05f;
        cam.farClipPlane = 2000f;
        cam.allowMSAA = false;
        cam.allowHDR = false;
        cam.clearFlags = CameraClearFlags.SolidColor;
        var rt = new RenderTexture(W, H, 24, RenderTextureFormat.ARGB32) { antiAliasing = 1 };
        var tex = new Texture2D(W, H, TextureFormat.RGB24, false);
        var sky = new Color(cfg.sky[0], cfg.sky[1], cfg.sky[2]);
        Material skyMat = null;
        if (cfg.sky_blend)
        {
            skyMat = new Material(Shader.Find("Skybox/SkyBlend"));
            foreach (var n in new[] { "A", "B" })
            {
                var ti = (TextureImporter)AssetImporter.GetAtPath($"Assets/Sky/sky_{n}.png");
                if (ti != null) { ti.mipmapEnabled = false; ti.wrapModeV = TextureWrapMode.Clamp; ti.textureCompression = TextureImporterCompression.Uncompressed; ti.SaveAndReimport(); }
                skyMat.SetTexture("_Tex" + n, AssetDatabase.LoadAssetAtPath<Texture2D>($"Assets/Sky/sky_{n}.png"));
            }
            RenderSettings.skybox = skyMat;
        }

        void Shot(string file, bool showProxy, Color bg)
        {
            proxy.SetActive(showProxy);
            cam.backgroundColor = bg;
            cam.targetTexture = rt;
            cam.Render();
            cam.Render();                                       // 첫 프레임은 정렬 버퍼가 비어 있을 수 있다
            RenderTexture.active = rt;
            tex.ReadPixels(new Rect(0, 0, W, H), 0, 0);
            tex.Apply();
            File.WriteAllBytes(Path.Combine(cfg.out_dir, file), tex.EncodeToPNG());
            RenderTexture.active = null;
            cam.targetTexture = null;
        }

        void Place(Shot_ s)
        {
            cam.fieldOfView = s.vfov;
            cam.aspect = (float)W / H;
            cam.transform.SetPositionAndRotation(V(s.pos), Quaternion.LookRotation(V(s.fwd), V(s.up)));
        }
        bool Want(string m) => cfg.modes == null || cfg.modes.Length == 0 || Array.IndexOf(cfg.modes, m) >= 0;
        // 스플랫을 껐다 켜면 OnEnable → Reload 로 PLY 를 다시 읽는다 — 스플랫 샷을 먼저 다 찍고 한 번만 끈다
        foreach (var s in cfg.shots)
        {
            Place(s);
            if (skyMat != null) { skyMat.SetFloat("_Blend", s.sky_w); cam.clearFlags = CameraClearFlags.Skybox; }
            if (Want("splat")) Shot(s.name + "_splat.png", false, Color.black);
            cam.clearFlags = CameraClearFlags.SolidColor;
            if (Want("both")) Shot(s.name + "_both.png", true, sky);
        }
        foreach (var r in rs) r.gameObject.SetActive(false);
        if (Want("proxy"))
            foreach (var s in cfg.shots)
            {
                Place(s);
                Shot(s.name + "_proxy.png", true, sky);
            }
        proxy.SetActive(true);
        Debug.Log($"[SplatOverlay] 완료: 샷 {cfg.shots.Length} → {cfg.out_dir}");
    }
}
