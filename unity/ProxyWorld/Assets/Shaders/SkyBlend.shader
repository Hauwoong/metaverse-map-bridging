// 12/03 신경 하늘 (코드/신경하늘.py render) 의 A·B 파노라마 두 장을 w 로 섞는 하늘 상자.
// 텍스처 = 위도·경도 (가운데 = Unity +Z = 사양 +x 길 앞, 위쪽 행 = 천정). _Blend = A 의 몫 w (SkyBlend.cs 가 플레이어 x 로 정한다).
// 학습기(v3_gsplat_학습.py)의 합성 C = C_gs + (1 − α)·sky 와 같게, 스플랫은 이 배경 위에 그려진다.
Shader "Skybox/SkyBlend"
{
    Properties
    {
        _TexA ("Sky A (lat-long)", 2D) = "white" {}
        _TexB ("Sky B (lat-long)", 2D) = "white" {}
        _Blend ("w (A share)", Range(0, 1)) = 1
    }
    SubShader
    {
        Tags { "Queue" = "Background" "RenderType" = "Background" "PreviewType" = "Skybox" }
        Cull Off ZWrite Off
        Pass
        {
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #include "UnityCG.cginc"
            sampler2D _TexA, _TexB;
            float _Blend;
            struct v2f { float4 pos : SV_POSITION; float3 dir : TEXCOORD0; };
            v2f vert (appdata_base v)
            {
                v2f o;
                o.pos = UnityObjectToClipPos(v.vertex);
                o.dir = v.vertex.xyz;
                return o;
            }
            fixed4 frag (v2f i) : SV_Target
            {
                float3 d = normalize(i.dir);
                float2 uv = float2(atan2(d.x, d.z) / (2 * UNITY_PI) + 0.5, asin(clamp(d.y, -1, 1)) / UNITY_PI + 0.5);
                // 경도 둘레에서 미분이 튀어 이음선이 생기지 않게 밉 0 으로 읽는다
                fixed4 a = tex2Dlod(_TexA, float4(uv, 0, 0));
                fixed4 b = tex2Dlod(_TexB, float4(uv, 0, 0));
                return lerp(b, a, _Blend);
            }
            ENDCG
        }
    }
}
