// M2 시연용 1인칭 걷기 — WASD 이동, 마우스 둘러보기, Shift 달리기, Tab 대리 세계(분할색) 보이기/숨기기.
// 충돌체 = 대리 지형 높이맵 (3DGS 에는 충돌이 없다 — 대리 세계의 두 번째 쓸모, 계획 v3.10).
using UnityEngine;

[RequireComponent(typeof(CharacterController))]
public class FirstPersonWalk : MonoBehaviour
{
    public float walkSpeed = 1.6f;      // m/s — 걷는 속도
    public float runSpeed = 5f;
    public float lookSpeed = 2f;
    public Transform head;
    public GameObject proxyVisual;      // Tab 으로 겹쳐 보기 (대리 세계 렌더러들의 부모)

    CharacterController cc;
    float pitch, vy;

    void Start()
    {
        cc = GetComponent<CharacterController>();
        Cursor.lockState = CursorLockMode.Locked;
    }

    void Update()
    {
        if (Input.GetKeyDown(KeyCode.Escape)) Cursor.lockState = CursorLockMode.None;
        if (Input.GetMouseButtonDown(0)) Cursor.lockState = CursorLockMode.Locked;
        if (Input.GetKeyDown(KeyCode.Tab) && proxyVisual != null) proxyVisual.SetActive(!proxyVisual.activeSelf);

        if (Cursor.lockState == CursorLockMode.Locked)
        {
            transform.Rotate(0, Input.GetAxis("Mouse X") * lookSpeed, 0);
            pitch = Mathf.Clamp(pitch - Input.GetAxis("Mouse Y") * lookSpeed, -80, 80);
            if (head) head.localEulerAngles = new Vector3(pitch, 0, 0);
        }
        float sp = Input.GetKey(KeyCode.LeftShift) ? runSpeed : walkSpeed;
        var mv = (transform.forward * Input.GetAxis("Vertical") + transform.right * Input.GetAxis("Horizontal")) * sp;
        vy = cc.isGrounded ? -1f : vy - 9.8f * Time.deltaTime;
        mv.y = vy;
        cc.Move(mv * Time.deltaTime);
    }
}
