// 12/03 플레이어 위치의 하늘 w 로 SkyBlend 하늘 상자를 섞는다 (계획 문제 1 '하늘 = A·B 를 필드로 섞음').
// w(x) = 환경 필드 성분의 중앙선 값 (신경하늘.py 와 같은 성분, 길 밖은 A 뒤 = 1, B 너머 = 0). 사양 x = Unity Z.
using UnityEngine;

public class SkyBlend : MonoBehaviour
{
    public Transform target;          // 보통 플레이어
    public float[] xs;                // 사양 x (m), 오름차순
    public float[] ws;                // 그 자리 w (A 의 몫)

    float W(float x)
    {
        if (xs == null || xs.Length == 0) return 1f;
        if (x <= xs[0]) return 1f;
        if (x >= xs[xs.Length - 1]) return 0f;
        int i = 1;
        while (xs[i] < x) i++;
        float t = (x - xs[i - 1]) / (xs[i] - xs[i - 1]);
        return Mathf.Lerp(ws[i - 1], ws[i], t);
    }

    void Update()
    {
        if (target == null || RenderSettings.skybox == null) return;
        RenderSettings.skybox.SetFloat("_Blend", W(target.position.z));
    }
}
