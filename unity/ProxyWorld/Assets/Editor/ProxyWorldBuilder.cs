// v3 ④ 대리 세계 빌더 — 코드/대리세계_사양.py 가 만든 사양을 읽어 세계를 짓고,
// 웨이포인트 카메라마다 분할(ADE20K 색)·깊이(m)를 렌더해 unity/out/ 에 내보낸다.
//
// 배치 실행 (그래픽 필요 — -nographics 를 쓰지 않는다):
//   Unity.exe -batchmode -projectPath unity/ProxyWorld -executeMethod ProxyWorldBuilder.BuildAndRender -quit -logFile unity/build.log
//
// 좌표 (사양 → Unity, 이 파일의 ToUnity 한 곳에서만 바꾼다):
//   사양: 오른손, x = 경로 진행, y = 왼쪽, z = 위 (m)
//   Unity: 왼손, X = 오른쪽 = −y, Y = 위 = z, Z = 앞 = x
//
// 지형은 Unity Terrain 이 아니라 격자 메시로 짓는다. 지면 종류를 점 필터 텍스처로 칠해야
// 분할 지도에서 earth/sand 경계 색이 섞이지 않는다 (Terrain 스플랫맵은 경계를 섞는다).
// 시연용 Terrain·스플랫맵은 같은 사양으로 따로 만든다.
using System;
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class ProxyWorldBuilder
{
    [Serializable] class Terrain_ { public float x0, dx, y0, dy, zmin, zmax, path_x0, path_x1; public int nx, ny, ground_nx, ground_ny; public string heights_file, ground_file; public string[] ground_classes; }
    // 나무 = 부품 목록 (사양 v3). 중심 c, 축 a(국소 위), 앞 f(국소 앞, a 에 수직), 크기 s = (너비, 축 방향 길이, 앞 방향 두께) — 전체 길이 m.
    [Serializable] class Part_ { public string kind; public float cx, cy, cz, ax, ay, az, fx, fy, fz, sx, sy, sz; }
    // seg = 생성 조건 분할 색 이름, kind_seg = 채점용 종 분할 색 이름 (12/01 T2). 비어 있으면 "tree" (옛 사양).
    [Serializable] class Tree_ { public float x, y, z, w, height; public string kind, seg, kind_seg; public Part_[] parts; }
    [Serializable] class Cam_ { public int k; public float x, y, z, yaw_deg, pitch_deg, w_center, w_mean; }
    [Serializable] class Sub_ { public string name; public int k0; public float x, y, z, yaw_deg, pitch_deg, w_center, w_mean; }
    [Serializable] class Intr_ { public int width, height; public float vfov_deg; }
    // 보정 카메라 (v3.12): 실제 촬영의 화각·고개 각도로 A·B 끝을 렌더해 세계 매개변수를 맞춘다 (대리세계_보정.py)
    [Serializable] class Calib_ { public string name; public float x, y, z, yaw_deg, pitch_deg, vfov_deg; }
    [Serializable] class Pal_ { public string name; public int r, g, b; }
    [Serializable] class Spec_ { public int version; public Terrain_ terrain; public Tree_[] trees; public Cam_[] cameras; public Sub_[] substeps; public Sub_[] sides; public Calib_[] calib; public int calib_only; public Intr_ intrinsics; public Pal_[] palette; }

    static Vector3 ToUnity(float x, float y, float z) => new Vector3(-y, z, x);

    // 나무 재질은 (seg, kind_seg) 쌍마다 하나. 렌더할 때 색만 바꿔 _seg.png 와 _kind.png 두 장을 찍는다.
    static readonly Dictionary<string, (Material mat, string seg, string kind)> treeMats = new Dictionary<string, (Material, string, string)>();
    static string Or(string v, string d) => string.IsNullOrEmpty(v) ? d : v;
    static void SetTreeColors(Dictionary<string, Color32> pal, bool kindPass)
    {
        foreach (var m in treeMats.Values) m.mat.color = pal[kindPass ? m.kind : m.seg];
    }

    static string Root => Path.GetFullPath(Path.Combine(Application.dataPath, "..", ".."));   // unity/
    static string OutDir => Path.Combine(Root, "out");

    [MenuItem("Proxy/Build And Render")]
    public static void BuildAndRender()
    {
        var specPath = Path.Combine(Application.streamingAssetsPath, "proxy_world.json");
        var spec = JsonUtility.FromJson<Spec_>(File.ReadAllText(specPath));
        var pal = new Dictionary<string, Color32>();
        foreach (var p in spec.palette) pal[p.name] = new Color32((byte)p.r, (byte)p.g, (byte)p.b, 255);

        // 메시·텍스처·재질 에셋을 저장할 폴더를 먼저 만든다 (없으면 CreateAsset 이 실패한다)
        if (!AssetDatabase.IsValidFolder("Assets/Scenes")) AssetDatabase.CreateFolder("Assets", "Scenes");
        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        var world = new GameObject("ProxyWorld");
        BuildTerrain(spec, pal, world.transform);
        BuildTrees(spec, pal, world.transform);
        EditorSceneManager.SaveScene(scene, "Assets/Scenes/ProxyWorld.unity");

        Directory.CreateDirectory(OutDir);
        RenderAll(spec, pal);
        Debug.Log($"[ProxyWorld] 완료: 나무 {spec.trees.Length}, 카메라 {spec.cameras.Length} → {OutDir}");
    }

    static void BuildTerrain(Spec_ s, Dictionary<string, Color32> pal, Transform parent)
    {
        var t = s.terrain;
        var dir = Application.streamingAssetsPath;
        var hb = File.ReadAllBytes(Path.Combine(dir, t.heights_file));
        var gb = File.ReadAllBytes(Path.Combine(dir, t.ground_file));
        if (hb.Length != t.nx * t.ny * 4 || gb.Length != t.ground_nx * t.ground_ny)
            throw new Exception($"격자 크기 불일치: heights {hb.Length} ground {gb.Length} nx {t.nx} ny {t.ny}");

        var verts = new Vector3[t.nx * t.ny];
        var uvs = new Vector2[t.nx * t.ny];
        for (int iy = 0; iy < t.ny; iy++)
            for (int ix = 0; ix < t.nx; ix++)
            {
                int i = iy * t.nx + ix;
                float z = BitConverter.ToSingle(hb, i * 4);
                verts[i] = ToUnity(t.x0 + ix * t.dx, t.y0 + iy * t.dy, z);
                uvs[i] = new Vector2((float)ix / (t.nx - 1), (float)iy / (t.ny - 1));   // 지면 지도는 같은 범위를 ground_up 배로 덮는다
            }
        var tris = new List<int>();
        for (int iy = 0; iy < t.ny - 1; iy++)
            for (int ix = 0; ix < t.nx - 1; ix++)
            {
                int a = iy * t.nx + ix, b = a + 1, c = a + t.nx, d = c + 1;
                // Unity 는 위에서 볼 때 시계 방향이 앞면. b 는 Z+(앞), c 는 X−(왼쪽)이라
                // a→c→b, b→c→d 가 시계 방향이다 (a→b→c 로 두면 뒷면이 되어 Unlit 에서 안 보인다).
                tris.AddRange(new[] { a, c, b, b, c, d });
            }
        var mesh = new Mesh { indexFormat = UnityEngine.Rendering.IndexFormat.UInt32, vertices = verts, uv = uvs, triangles = tris.ToArray() };
        mesh.RecalculateNormals();
        mesh.RecalculateBounds();
        AssetDatabase.CreateAsset(mesh, "Assets/Scenes/ProxyTerrainMesh.asset");

        // 지면 종류 텍스처 (점 필터 — 경계 색이 섞이지 않게)
        var tex = new Texture2D(t.ground_nx, t.ground_ny, TextureFormat.RGB24, false) { filterMode = FilterMode.Point, wrapMode = TextureWrapMode.Clamp };
        var px = new Color32[t.ground_nx * t.ground_ny];
        for (int i = 0; i < px.Length; i++) px[i] = pal[t.ground_classes[gb[i]]];
        tex.SetPixels32(px);
        tex.Apply();
        AssetDatabase.CreateAsset(tex, "Assets/Scenes/ProxyGroundClass.asset");

        var go = new GameObject("Terrain", typeof(MeshFilter), typeof(MeshRenderer), typeof(MeshCollider));
        go.transform.SetParent(parent, false);
        go.GetComponent<MeshFilter>().sharedMesh = mesh;
        go.GetComponent<MeshCollider>().sharedMesh = mesh;
        var mat = new Material(Shader.Find("Unlit/Texture")) { mainTexture = tex };
        AssetDatabase.CreateAsset(mat, "Assets/Scenes/ProxyGroundSeg.mat");
        go.GetComponent<MeshRenderer>().sharedMaterial = mat;
    }

    static void BuildTrees(Spec_ s, Dictionary<string, Color32> pal, Transform parent)
    {
        treeMats.Clear();
        var root = new GameObject("Trees").transform;
        root.SetParent(parent, false);
        int n = 0;
        foreach (var tr in s.trees)
        {
            string seg = Or(tr.seg, "tree"), ks = Or(tr.kind_seg, seg);
            if (!pal.ContainsKey(seg) || !pal.ContainsKey(ks)) throw new Exception($"팔레트에 없는 나무 분할 색: {seg} / {ks}");
            string key = seg + "|" + ks;
            if (!treeMats.ContainsKey(key))
            {
                var m = new Material(Shader.Find("Unlit/Color")) { color = pal[seg] };
                AssetDatabase.CreateAsset(m, $"Assets/Scenes/ProxyTreeSeg_{seg}_{ks}.mat");
                treeMats[key] = (m, seg, ks);
            }
            var mat = treeMats[key].mat;
            foreach (var p in tr.parts)
            {
                // 원기둥 기본: 지름 1, 높이 2 / 구 기본: 지름 1 / 상자(12/02 건물) 기본: 한 변 1
                var prim = p.kind == "cyl" ? PrimitiveType.Cylinder : p.kind == "box" ? PrimitiveType.Cube : PrimitiveType.Sphere;
                var go = GameObject.CreatePrimitive(prim);
                UnityEngine.Object.DestroyImmediate(go.GetComponent<Collider>());
                go.transform.SetParent(root, false);
                go.transform.position = ToUnity(p.cx, p.cy, p.cz);
                // 방향 벡터는 ToUnity 로 옮긴 뒤 회전을 만든다 (좌표 반사가 들어 있어 쿼터니언을 직접 옮기면 안 된다)
                go.transform.rotation = Quaternion.LookRotation(ToUnity(p.fx, p.fy, p.fz), ToUnity(p.ax, p.ay, p.az));
                go.transform.localScale = new Vector3(p.sx, p.kind == "cyl" ? p.sy * 0.5f : p.sy, p.sz);
                go.GetComponent<MeshRenderer>().sharedMaterial = mat;
                n++;
            }
        }
        Debug.Log($"[ProxyWorld] 나무 부품 {n}");
    }

    static void RenderAll(Spec_ s, Dictionary<string, Color32> pal)
    {
        int W = s.intrinsics.width, H = s.intrinsics.height;
        var camGo = new GameObject("RenderCam");
        var cam = camGo.AddComponent<Camera>();
        cam.fieldOfView = s.intrinsics.vfov_deg;
        cam.nearClipPlane = 0.05f;
        cam.farClipPlane = 1000f;
        cam.allowMSAA = false;
        cam.allowHDR = false;
        var depthShader = Shader.Find("Hidden/ProxyDepth");
        if (depthShader == null) throw new Exception("Hidden/ProxyDepth 셰이더를 찾지 못했다");

        var segRT = new RenderTexture(W, H, 24, RenderTextureFormat.ARGB32) { antiAliasing = 1 };
        var depRT = new RenderTexture(W, H, 24, RenderTextureFormat.RFloat) { antiAliasing = 1 };
        var segTex = new Texture2D(W, H, TextureFormat.RGB24, false);
        var depTex = new Texture2D(W, H, TextureFormat.RFloat, false);
        var log = new List<string>();

        void Shot(string name, Vector3 pos, Quaternion rot)
        {
            cam.transform.SetPositionAndRotation(pos, rot);
            cam.aspect = (float)W / H;
            cam.clearFlags = CameraClearFlags.SolidColor;
            cam.backgroundColor = pal["sky"];
            cam.targetTexture = segRT;
            cam.Render();
            RenderTexture.active = segRT;
            segTex.ReadPixels(new Rect(0, 0, W, H), 0, 0);
            segTex.Apply();
            File.WriteAllBytes(Path.Combine(OutDir, name + "_seg.png"), segTex.EncodeToPNG());

            // 채점용 종 분할 (종_일치율.py): 나무 색만 kind_seg 로 바꿔 한 번 더
            SetTreeColors(pal, true);
            cam.Render();
            segTex.ReadPixels(new Rect(0, 0, W, H), 0, 0);
            segTex.Apply();
            File.WriteAllBytes(Path.Combine(OutDir, name + "_kind.png"), segTex.EncodeToPNG());
            SetTreeColors(pal, false);

            cam.backgroundColor = Color.clear;   // 깊이 0 = 하늘
            cam.targetTexture = depRT;
            cam.RenderWithShader(depthShader, "RenderType");
            RenderTexture.active = depRT;
            depTex.ReadPixels(new Rect(0, 0, W, H), 0, 0);
            depTex.Apply();
            File.WriteAllBytes(Path.Combine(OutDir, name + "_depth.f32"), depTex.GetRawTextureData());   // 행 = 아래→위
            RenderTexture.active = null;
            cam.targetTexture = null;
            var e = rot.eulerAngles;
            log.Add($"{{\"name\":\"{name}\",\"unity_pos\":[{pos.x},{pos.y},{pos.z}],\"unity_euler\":[{e.x},{e.y},{e.z}]}}");
        }

        if (s.calib != null)      // 보정 카메라 — 자기 화각으로 찍고 되돌린다
        {
            foreach (var c in s.calib)
            {
                cam.fieldOfView = c.vfov_deg > 0 ? c.vfov_deg : s.intrinsics.vfov_deg;
                Shot(c.name, ToUnity(c.x, c.y, c.z), Quaternion.Euler(-c.pitch_deg, -c.yaw_deg, 0));
            }
            cam.fieldOfView = s.intrinsics.vfov_deg;
        }
        if (s.calib_only != 0)    // 대리세계_보정.py: 웨이포인트·중간·전경은 건너뛴다
        {
            File.WriteAllText(Path.Combine(OutDir, "renders.json"),
                "{\"width\":" + W + ",\"height\":" + H + ",\"vfov_deg\":" + s.intrinsics.vfov_deg +
                ",\"depth_rows\":\"bottom_to_top\",\"calib_only\":true,\"shots\":[" + string.Join(",", log) + "]}");
            UnityEngine.Object.DestroyImmediate(camGo);
            return;
        }
        foreach (var c in s.cameras)
        {
            var pos = ToUnity(c.x, c.y, c.z);
            // 사양 yaw: +x 기준 왼쪽(+y)으로 돌면 양수 → Unity Y 축 회전은 오른쪽이 양수라 부호 반전.
            // 사양 pitch: 위가 양수 → Unity X 축 회전은 아래가 양수라 부호 반전.
            var rot = Quaternion.Euler(-c.pitch_deg, -c.yaw_deg, 0);
            Shot($"wp{c.k:D2}", pos, rot);
        }
        if (s.substeps != null)   // 웨이포인트 사이 중간 카메라 (키프레임 연쇄의 짧은 걸음)
            foreach (var c in s.substeps)
                Shot(c.name, ToUnity(c.x, c.y, c.z), Quaternion.Euler(-c.pitch_deg, -c.yaw_deg, 0));
        if (s.sides != null)      // 좌·우 뷰 (정면마다 ±yaw) — 3DGS 다리 구간이 레일이 되지 않게
            foreach (var c in s.sides)
                Shot(c.name, ToUnity(c.x, c.y, c.z), Quaternion.Euler(-c.pitch_deg, -c.yaw_deg, 0));
        // 확인용: 위에서 비스듬히 내려다본 전경
        var mid = ToUnity((s.terrain.path_x0 + s.terrain.path_x1) * 0.5f, 0, s.terrain.zmax);
        Shot("overview", mid + new Vector3(0, 45, -45), Quaternion.Euler(40, 0, 0));

        File.WriteAllText(Path.Combine(OutDir, "renders.json"),
            "{\"width\":" + W + ",\"height\":" + H + ",\"vfov_deg\":" + s.intrinsics.vfov_deg +
            ",\"depth_rows\":\"bottom_to_top\",\"shots\":[" + string.Join(",", log) + "]}");
        UnityEngine.Object.DestroyImmediate(camGo);
    }
}
