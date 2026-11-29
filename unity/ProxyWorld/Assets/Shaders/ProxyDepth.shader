// 대리 세계 깊이 패스: 카메라 앞쪽 거리(눈 좌표 z, m)를 R 채널 float 로 낸다.
// Camera.RenderWithShader(shader, "RenderType") 로 쓴다 — 장면 재질은 모두 RenderType=Opaque.
// 배경(하늘)은 카메라 clear 색 0 으로 남는다 → 파이썬에서 0 = 하늘(무한)로 읽는다.
Shader "Hidden/ProxyDepth"
{
    SubShader
    {
        Tags { "RenderType" = "Opaque" }
        Pass
        {
            ZWrite On
            Cull Off
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #include "UnityCG.cginc"

            struct v2f { float4 pos : SV_POSITION; float d : TEXCOORD0; };

            v2f vert (appdata_base v)
            {
                v2f o;
                o.pos = UnityObjectToClipPos(v.vertex);
                o.d = -UnityObjectToViewPos(v.vertex).z;
                return o;
            }

            float4 frag (v2f i) : SV_Target { return float4(i.d, 0, 0, 1); }
            ENDCG
        }
    }
}
