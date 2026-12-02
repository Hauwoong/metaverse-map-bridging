// M2 걷기 장면 만들기 (계획 v3.7 12/08 — "병합 PLY → Unity import, 1인칭 컨트롤러로 걷기").
//
// 마지막 BuildAndRender 가 저장한 ProxyWorld 장면을 열어
//   - 대리 지형에 MeshCollider (충돌체 = 대리 지형), 지형·나무 렌더러는 'ProxyVisual' 로 묶어 처음엔 숨긴다 (Tab 으로 겹쳐 보기)
//   - 합동 3DGS PLY 를 GaussianSplatRenderer 로 (변환 = 사양 → Unity · 정규화 → 사양, 코드/M2_워크스루.py 가 json 으로 준다)
//   - A 쪽 출구 뒤 10 m 에 플레이어 (CharacterController + FirstPersonWalk), 앞(+x) 을 본다
//   - Windows 그래픽 API = D3D12 (aras-p 스플랫은 D3D11 에서 안 돈다)
// 를 하고 Assets/Scenes/M2_Walk.unity 로 저장한다. 에디터에서 그 장면을 열고 Play.
//
// 실행: Unity.exe -batchmode -projectPath unity/ProxyWorld -executeMethod M2Walk.Build -walkConfig <json> -quit
//   json: {"ply": 경로, "m": [16 행 우선 정규화 → Unity], "start": [Unity x, y, z]}
using System;
using System.IO;
using GaussianSplatting.Runtime;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;

public static class M2Walk
{
    // sky_xs·sky_ws (12/03): 있으면 신경 하늘 A·B 파노라마 (Assets/Sky/sky_{A,B}.png) 를 w(x) 로 섞는 하늘 상자를 쓴다
    [Serializable] class Cfg_ { public string ply; public float[] m; public float[] start; public float[] sky_xs; public float[] sky_ws; }

    static string Arg(string key)
    {
        var a = Environment.GetCommandLineArgs();
        for (int i = 0; i < a.Length - 1; i++) if (a[i] == key) return a[i + 1];
        throw new Exception($"{key} 인자가 없다");
    }

    public static void Build()
    {
        var cfg = JsonUtility.FromJson<Cfg_>(File.ReadAllText(Arg("-walkConfig")));
        PlayerSettings.SetUseDefaultGraphicsAPIs(BuildTarget.StandaloneWindows64, false);
        PlayerSettings.SetGraphicsAPIs(BuildTarget.StandaloneWindows64, new[] { GraphicsDeviceType.Direct3D12 });

        EditorSceneManager.OpenScene("Assets/Scenes/ProxyWorld.unity", OpenSceneMode.Single);
        var proxy = GameObject.Find("ProxyWorld") ?? throw new Exception("ProxyWorld 가 장면에 없다");
        var cam0 = GameObject.Find("RenderCam");
        if (cam0) UnityEngine.Object.DestroyImmediate(cam0);

        // 충돌체: 지형 메시 (이름에 Terrain 이 들어간 MeshFilter) — 렌더러와 떼어 둔다
        var colliders = new GameObject("ProxyColliders");
        var visual = new GameObject("ProxyVisual");
        foreach (var mf in proxy.GetComponentsInChildren<MeshFilter>(true))
            if (mf.name.ToLower().Contains("terrain") || mf.sharedMesh != null && mf.sharedMesh.vertexCount > 10000)
            {
                var c = new GameObject(mf.name + "_Collider");
                c.transform.SetPositionAndRotation(mf.transform.position, mf.transform.rotation);
                c.transform.localScale = mf.transform.lossyScale;
                c.transform.SetParent(colliders.transform, true);
                c.AddComponent<MeshCollider>().sharedMesh = mf.sharedMesh;
            }
        proxy.transform.SetParent(visual.transform, true);
        foreach (var col in proxy.GetComponentsInChildren<Collider>(true)) UnityEngine.Object.DestroyImmediate(col);
        visual.SetActive(false);

        var m = cfg.m;
        var go = new GameObject("MergedSplat");
        var c0 = new Vector3(m[0], m[4], m[8]);
        var c1 = new Vector3(m[1], m[5], m[9]);
        var c2 = new Vector3(m[2], m[6], m[10]);
        float s = c1.magnitude, det = Vector3.Dot(Vector3.Cross(c0, c1), c2);
        go.transform.SetPositionAndRotation(new Vector3(m[3], m[7], m[11]), Quaternion.LookRotation(c2 / s, c1 / s));
        go.transform.localScale = new Vector3(det < 0 ? -s : s, s, s);
        go.AddComponent<GaussianSplatRenderer>().m_SourcePath = cfg.ply;
        new GameObject("SplatOptions").AddComponent<GaussianSplatRenderingOptions>();

        var player = new GameObject("Player");
        player.transform.position = new Vector3(cfg.start[0], cfg.start[1], cfg.start[2]);
        player.transform.rotation = Quaternion.LookRotation(Vector3.forward, Vector3.up);   // 사양 +x = Unity +Z
        var cc = player.AddComponent<CharacterController>();
        cc.height = 1.7f;
        cc.radius = 0.3f;
        cc.center = new Vector3(0, -0.75f, 0);                     // 눈 = 플레이어 위치 (지면 위 1.6 m)
        var head = new GameObject("Head");
        head.transform.SetParent(player.transform, false);
        var cam = head.AddComponent<Camera>();
        cam.tag = "MainCamera";
        cam.fieldOfView = 50;
        cam.nearClipPlane = 0.05f;
        cam.farClipPlane = 2000f;
        cam.clearFlags = CameraClearFlags.SolidColor;
        cam.backgroundColor = new Color(0.55f, 0.72f, 0.92f);
        var fp = player.AddComponent<FirstPersonWalk>();
        fp.head = head.transform;
        fp.proxyVisual = visual;

        if (cfg.sky_xs != null && cfg.sky_xs.Length > 1)
        {
            foreach (var n in new[] { "A", "B" })
            {
                var ti = (TextureImporter)AssetImporter.GetAtPath($"Assets/Sky/sky_{n}.png");
                if (ti != null)
                {
                    ti.mipmapEnabled = false;
                    ti.wrapModeU = TextureWrapMode.Repeat;
                    ti.wrapModeV = TextureWrapMode.Clamp;
                    ti.textureCompression = TextureImporterCompression.Uncompressed;
                    ti.SaveAndReimport();
                }
            }
            var mat = new Material(Shader.Find("Skybox/SkyBlend"));
            mat.SetTexture("_TexA", AssetDatabase.LoadAssetAtPath<Texture2D>("Assets/Sky/sky_A.png"));
            mat.SetTexture("_TexB", AssetDatabase.LoadAssetAtPath<Texture2D>("Assets/Sky/sky_B.png"));
            AssetDatabase.CreateAsset(mat, "Assets/Sky/SkyBlend.mat");
            RenderSettings.skybox = mat;
            cam.clearFlags = CameraClearFlags.Skybox;
            var sb = player.AddComponent<SkyBlend>();
            sb.target = player.transform;
            sb.xs = cfg.sky_xs;
            sb.ws = cfg.sky_ws;
        }

        var light = new GameObject("Sun").AddComponent<Light>();
        light.type = LightType.Directional;
        light.transform.rotation = Quaternion.Euler(50, 30, 0);

        EditorSceneManager.SaveScene(EditorSceneManager.GetActiveScene(), "Assets/Scenes/M2_Walk.unity");
        AssetDatabase.SaveAssets();
        Debug.Log($"[M2Walk] 저장: Assets/Scenes/M2_Walk.unity — 충돌체 {colliders.transform.childCount}, 스플랫 {cfg.ply}, 시작 {player.transform.position}");
    }
}
